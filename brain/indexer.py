"""Incremental indexing pipeline for Second Brain.

Everything the search / related-notes / graph / backlink features need is
derived from the note files (and imported PDFs) and kept in SQLite:

- chunks      -> passage-level embeddings + FTS (notes and PDF pages)
- embeddings  -> one vector per note: the average of its passage vectors
- metadata    -> note_files cache so listing never reads note files
- full text   -> FTS5 index for keyword search (PDF text included)
- [[links]]   -> note_links edges (+ pending targets that resolve later)

Indexing is incremental twice over: unchanged notes are skipped via a
content hash, and within a changed note only new/edited passages are
re-embedded (vectors are reused by passage hash). Re-indexing a 500-page PDF
because you added one highlight embeds one passage, not two thousand.
"""
import hashlib
import logging
import math
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from brain import chunks as chunking
from brain import db, storage
from brain.embeddings import embed, embed_batch

log = logging.getLogger(__name__)

# Bump when the way notes are indexed changes, so every note is re-indexed once.
INDEX_VERSION = "v2-chunks"
EMBED_BATCH = 64

WIKI_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# path -> {"done": n, "total": m} while a note is being embedded (read by the web UI)
PROGRESS: dict[str, dict] = {}
_PROGRESS_LOCK = threading.Lock()


class NoteFields(NamedTuple):
    title: str
    tags: list
    created: str
    updated: str
    folder: str
    body_text: str
    raw: str
    content_format: str
    kind: str
    uid: str
    pdf_file: Path | None
    pdf_fingerprint: str


def strip_to_text(content: str, content_format: str) -> str:
    """Plain text used for full-text search."""
    if content_format == "html":
        text = re.sub(r"data-math=\"[^\"]*\"", " ", content)
        text = _TAG_RE.sub(" ", text)
    else:
        text = content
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


def content_hash(title: str, tags: list[str], body_text: str, extra: str = "") -> str:
    h = hashlib.sha1()
    for part in (INDEX_VERSION, title, ",".join(sorted(tags)), body_text, extra):
        h.update(part.encode("utf-8", "replace"))
        h.update(b"\x00")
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


def _note_fields(path: Path) -> NoteFields:
    """Read a note file. Raises on unreadable/corrupt files so callers can skip them."""
    post = storage.read_note(path)
    title = str(post.get("title", path.stem))
    tags = post.get("tags", []) or []
    created = str(post.get("created", "") or "")
    # Legacy notes predate the `updated` field — fall back to the file's mtime.
    updated = str(post.get("updated", "") or "")
    if not updated:
        try:
            updated = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
        except OSError:
            updated = ""
    fmt = post.get("content_format", "markdown")
    raw = post.content or ""
    kind = "pdf" if post.get("type") == "pdf" else "note"
    pdf_file, fingerprint = None, ""
    if kind == "pdf" and post.get("source_file"):
        pdf_file = storage.file_path(str(post.get("source_file")))
        if pdf_file and pdf_file.is_file():
            st = pdf_file.stat()
            fingerprint = f"{post.get('pdf_sha1', '')}:{st.st_size}:{int(st.st_mtime)}"
        else:
            pdf_file = None
    return NoteFields(title, list(tags), created, updated, storage.relative_folder(path),
                      strip_to_text(raw, fmt), raw, fmt, kind, str(post.get("id") or ""),
                      pdf_file, fingerprint)


def _hash_of(f: NoteFields) -> str:
    # The uid is included so a note that just received an id gets re-indexed
    # (study cards find their note through it).
    return content_hash(f.title, f.tags, f.body_text, f"{f.pdf_fingerprint}|{f.uid}")


def _needs_index(path: Path, full: bool, indexed: set[str]) -> tuple[bool, NoteFields | None]:
    """Return (needs_work, fields). fields is None when the file can't be read."""
    try:
        fields = _note_fields(path)
    except Exception as e:
        log.warning("Skipping unreadable note %s: %s", path, e)
        return False, None
    key = str(path)
    if not full and key in indexed:
        meta = db.get_file_meta(key)
        if meta and meta["content_hash"] == _hash_of(fields) and db.has_chunks(key):
            return False, fields
    return True, fields


def _prepare(path: Path, f: NoteFields) -> dict:
    """Work out a note's passages (extracting PDF text if needed)."""
    note_chunks = chunking.chunk_note(f.title, f.raw, f.content_format)
    fts_body = f.body_text
    ocr_pages = 0
    if f.kind == "pdf" and f.pdf_file:
        from brain import pdfs
        try:
            pages, ocr_pages = pdfs.extract_pages(f.pdf_file)
        except Exception as e:
            log.warning("Could not read PDF %s: %s", f.pdf_file, e)
            pages = []
        if not f.body_text.strip():
            note_chunks = []  # no notes yet: don't index a title-only placeholder
        page_chunks = chunking.chunk_pages(pages, start_ord=len(note_chunks))
        note_chunks = note_chunks + page_chunks
        if not note_chunks:
            note_chunks = [{"ord": 0, "page": None, "text": f.title}]
        fts_body = (f.body_text + "\n" + "\n".join(pages)).strip()
    for c in note_chunks:
        c["embed_text"] = chunking.embed_text(f.title, c)
        c["text_hash"] = chunking.text_hash(c["embed_text"])
    return {"path": path, "fields": f, "chunks": note_chunks, "fts_body": fts_body, "ocr_pages": ocr_pages}


def _set_progress(key: str, done: int, total: int) -> None:
    with _PROGRESS_LOCK:
        PROGRESS[key] = {"done": done, "total": total}


def _clear_progress(key: str) -> None:
    with _PROGRESS_LOCK:
        PROGRESS.pop(key, None)


def _embed_prepared(preps: list[dict]) -> None:
    """Fill in a vector for every chunk, reusing stored vectors for unchanged passages."""
    todo = []
    for prep in preps:
        key = str(prep["path"])
        existing = db.existing_chunk_vectors(key)
        missing = 0
        for c in prep["chunks"]:
            vec = existing.get(c["text_hash"])
            if vec is not None:
                c["vector"] = vec
            else:
                todo.append((key, c))
                missing += 1
        prep["_missing"] = missing
        if missing > EMBED_BATCH:
            _set_progress(key, 0, missing)
    done_by_path: dict[str, int] = {}
    for i in range(0, len(todo), EMBED_BATCH):
        batch = todo[i:i + EMBED_BATCH]
        texts = [c["embed_text"] for _, c in batch]
        try:
            vectors = embed_batch(texts)
        except Exception as e:
            log.warning("Batch embedding failed (%s); falling back to one-by-one", e)
            vectors = [embed(t) for t in texts]
        for (key, c), vec in zip(batch, vectors):
            c["vector"] = vec
            done_by_path[key] = done_by_path.get(key, 0) + 1
        for key in {k for k, _ in batch}:
            with _PROGRESS_LOCK:
                if key in PROGRESS:
                    PROGRESS[key]["done"] = done_by_path[key]


def mean_vector(vectors: list[list[float]]) -> list[float]:
    """Normalised average — the note's overall direction in embedding space."""
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        for i, x in enumerate(v):
            acc[i] += x
    norm = math.sqrt(sum(x * x for x in acc)) or 1.0
    return [x / norm for x in acc]


def _store(prep: dict) -> None:
    path, f = prep["path"], prep["fields"]
    key = str(path)
    db.replace_chunks(key, [
        {"ord": c["ord"], "page": c["page"], "text": c["text"], "text_hash": c["text_hash"], "vector": c["vector"]}
        for c in prep["chunks"]
    ])
    db.upsert_note(key, f.title, mean_vector([c["vector"] for c in prep["chunks"]]))
    db.upsert_file_meta(key, f.title, f.tags, f.created, f.updated, f.folder, _hash_of(f), f.kind, f.uid)
    db.upsert_fts(key, f.title, f.tags, prep["fts_body"])
    # Wiki-links: resolve what we can, remember the rest for later.
    resolved, pending = [], []
    for t in parse_wiki_targets(f.raw):
        hit = resolve_target(t, f.folder)
        (resolved if hit else pending).append(hit or t)
    db.set_links(key, resolved)
    db.set_link_targets(key, pending)
    # This note's own arrival may resolve other notes' pending [[links]].
    db.resolve_pending_links(f.title, key)
    _clear_progress(key)


def index_note_file(path: Path, force: bool = False) -> bool:
    """Index (or re-index) one note file. Returns True if work was done."""
    db.init_db()
    path = Path(path)
    needs, fields = _needs_index(path, full=force, indexed=db.all_indexed_paths())
    if not needs or fields is None:
        return False
    try:
        prep = _prepare(path, fields)
        _embed_prepared([prep])
        _store(prep)
    finally:
        _clear_progress(str(path))
    return True


def index_many(paths: list[Path], full: bool = False) -> dict:
    """Index many notes, batching passage embeddings across notes. Returns stats."""
    db.init_db()
    indexed = db.all_indexed_paths()
    todo: list[tuple[Path, NoteFields]] = []
    skipped = 0
    for path in paths:
        needs, fields = _needs_index(path, full=full, indexed=indexed)
        if needs and fields is not None:
            todo.append((path, fields))
        else:
            skipped += 1
    done = 0
    for i in range(0, len(todo), 32):
        group = []
        for path, fields in todo[i:i + 32]:
            try:
                group.append(_prepare(path, fields))
            except Exception as e:
                log.warning("Failed to prepare %s: %s", path, e)
        _embed_prepared(group)
        for prep in group:
            try:
                _store(prep)
                done += 1
            except Exception as e:
                log.warning("Failed to index %s: %s", prep["path"], e)
            finally:
                _clear_progress(str(prep["path"]))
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
