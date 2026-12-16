"""Incremental indexing pipeline for Second Brain.

Everything the search / related-notes / graph / backlink features need is
derived from the note files and kept in SQLite:

- embeddings  -> sqlite-vec KNN index (batched for speed)
- metadata    -> note_files cache so listing never reads note files
- full text   -> FTS5 index for keyword search
- [[links]]   -> note_links edges (+ pending targets that resolve later)

Indexing is incremental: a SHA-1 content hash per note means unchanged notes
are skipped, so startup sync and reindex stay fast even with 50k notes.
"""
import hashlib
import logging
import re
from datetime import datetime
from pathlib import Path

from brain import db, storage
from brain.embeddings import embed, embed_batch

log = logging.getLogger(__name__)

WIKI_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_to_text(content: str, content_format: str) -> str:
    """Plain text used for embeddings and full-text search."""
    if content_format == "html":
        text = _TAG_RE.sub(" ", content)
        # Drop data-math payloads; the LaTeX source isn't useful for search.
        text = re.sub(r"data-math=\"[^\"]*\"", " ", text)
    else:
        text = content
    # Don't let wiki-link brackets pollute the embedding text.
    text = WIKI_RE.sub(lambda m: m.group(1), text)
    return _WS_RE.sub(" ", text).strip()


def parse_wiki_targets(content: str) -> list[str]:
    """Raw [[target]] titles in reading order, de-duplicated."""
    seen = []
    for m in WIKI_RE.finditer(content or ""):
        target = (m.group(1) or "").strip()
        if target and target not in seen:
            seen.append(target)
    return seen


def content_hash(title: str, tags: list[str], body_text: str) -> str:
    h = hashlib.sha1()
    h.update(title.encode("utf-8", "replace"))
    h.update(b"\x00")
    h.update(",".join(sorted(tags)).encode("utf-8", "replace"))
    h.update(b"\x00")
    h.update(body_text.encode("utf-8", "replace"))
    return h.hexdigest()


def resolve_target(target: str, src_folder: str = "") -> str | None:
    """Resolve a [[target]] title to a note path, or None.

    Exact case-insensitive title match; ties prefer the same folder as the
    source note, then fall back to the first match.
    """
    matches = db.find_by_title(target)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    for m in matches:
        if storage.relative_folder(Path(m)) == src_folder:
            return m
    return sorted(matches)[0]


def _note_fields(path: Path):
    """Read a note file → (title, tags, created, updated, folder, body_text).

    Raises on unreadable/corrupt files so callers can skip them."""
    post = storage.read_note(path)
    title = post.get("title", path.stem)
    tags = post.get("tags", []) or []
    created = post.get("created", "") or ""
    # Legacy notes predate the `updated` field — fall back to the file's mtime
    # so recency sorting still works for them.
    updated = post.get("updated", "") or ""
    if not updated:
        try:
            updated = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
        except OSError:
            updated = ""
    folder = storage.relative_folder(path)
    body_text = strip_to_text(post.content or "", post.get("content_format", "markdown"))
    return title, tags, created, updated, folder, body_text, post.content or ""


def _needs_index(path: Path, full: bool, indexed: set[str]) -> tuple[bool, tuple | None]:
    """Return (needs_work, fields). fields is None when the file can't be read."""
    try:
        fields = _note_fields(path)
    except Exception as e:
        log.warning("Skipping unreadable note %s: %s", path, e)
        return False, None
    title, tags, created, updated, folder, body_text, _raw = fields
    key = str(path)
    if not full and key in indexed:
        meta = db.get_file_meta(key)
        if meta and meta["content_hash"] == content_hash(title, tags, body_text):
            return False, fields
    return True, fields


def _store_index(path: Path, fields: tuple, vector: list[float]) -> None:
    title, tags, created, updated, folder, body_text, raw_content = fields
    key = str(path)
    h = content_hash(title, tags, body_text)
    db.upsert_note(key, title, vector)
    db.upsert_file_meta(key, title, tags, created, updated, folder, h)
    db.upsert_fts(key, title, tags, body_text)
    # Wiki-links: resolve what we can, remember the rest for later.
    targets = parse_wiki_targets(raw_content)
    resolved, pending = [], []
    for t in targets:
        hit = resolve_target(t, folder)
        (resolved if hit else pending).append(hit or t)
    db.set_links(key, resolved)
    db.set_link_targets(key, pending)
    # This note's own arrival may resolve other notes' pending [[links]].
    db.resolve_pending_links(title, key)


def index_note_file(path: Path) -> bool:
    """Index (or re-index) one note file. Returns True if work was done."""
    db.init_db()
    key = str(path)
    needs, fields = _needs_index(path, full=False, indexed=db.all_indexed_paths())
    if not needs or fields is None:
        return False
    title = fields[0]
    _store_index(path, fields, embed(f"{title}\n\n{fields[5]}"))
    return True


def index_many(paths: list[Path], full: bool = False) -> dict:
    """Index many notes with batched embedding. Returns stats."""
    db.init_db()
    indexed = db.all_indexed_paths()
    todo: list[tuple[Path, tuple]] = []
    skipped = 0
    for path in paths:
        needs, fields = _needs_index(path, full=full, indexed=indexed)
        if needs and fields is not None:
            todo.append((path, fields))
        else:
            skipped += 1
    done = 0
    # Batch the expensive part (model inference); the SQLite writes stay serial.
    for i in range(0, len(todo), 32):
        chunk = todo[i:i + 32]
        texts = [f"{fields[0]}\n\n{fields[5]}" for _, fields in chunk]
        try:
            vectors = embed_batch(texts)
        except Exception as e:
            log.warning("Batch embedding failed (%s); falling back to one-by-one", e)
            vectors = [embed(t) for t in texts]
        for (path, fields), vector in zip(chunk, vectors):
            try:
                _store_index(path, fields, vector)
                done += 1
            except Exception as e:
                log.warning("Failed to index %s: %s", path, e)
    return {"total": len(paths), "indexed": done, "skipped": skipped}


def sync_all(full: bool = False) -> dict:
    """Bring the whole index in line with the note files on disk.

    Incremental by default: only new/changed notes are (re-)embedded.
    Returns stats including pruned (deleted-file) rows.
    """
    db.init_db()
    paths = storage.list_notes()
    live = {str(p) for p in paths}
    pruned = db.prune_missing(live)
    stats = index_many(paths, full=full)
    stats["pruned"] = pruned
    return stats
