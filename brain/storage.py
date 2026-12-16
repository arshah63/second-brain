"""Read/write notes with YAML frontmatter and a rich-text HTML body.

Markdown notes from older versions remain supported. New/edited notes use
structured HTML as their canonical body so lists, formatting, colors and
engineering notation survive a save/reopen cycle exactly.
"""
import json
import os
import re
import shutil
import time
from datetime import date
from pathlib import Path

import frontmatter


def _data_dir() -> Path:
    override = os.environ.get("BRAIN_DATA_DIR")
    base = Path(override).expanduser() if override else Path.home() / "second-brain-data"
    base.mkdir(parents=True, exist_ok=True)
    return base


NOTES_DIR = _data_dir() / "notes"


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "untitled"


def _clean_folder(folder: str | None) -> Path:
    if not folder:
        return Path()
    raw = folder.replace("\\", "/").strip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("Invalid folder path")
    clean_parts = [slugify(p) for p in parts]
    return Path(*clean_parts) if clean_parts else Path()


def note_path(title: str, created: date | None = None, folder: str | None = None) -> Path:
    created = created or date.today()
    folder_path = _clean_folder(folder)
    return NOTES_DIR / folder_path / f"{created.isoformat()}-{slugify(title)}.md"


def create_note(title: str, content: str = "", tags: list[str] | None = None, folder: str | None = None, content_format: str = "html") -> Path:
    path = note_path(title, folder=folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path = path.with_name(f"{path.stem}-2.md")
    today = date.today().isoformat()
    post = frontmatter.Post(content)
    post["title"] = title
    post["created"] = today
    post["updated"] = today
    post["tags"] = tags or []
    post["content_format"] = content_format
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return path


def update_note(path: Path, *, title: str | None = None, tags: list[str] | None = None, content: str, content_format: str = "html") -> None:
    """Update a note. title/tags are optional: omitted fields keep their
    existing values. `updated` is always bumped."""
    post = frontmatter.load(path)
    if title is not None:
        post["title"] = title
    if tags is not None:
        post["tags"] = tags
    post["content_format"] = content_format
    post["updated"] = date.today().isoformat()
    post.content = content
    path.write_text(frontmatter.dumps(post), encoding="utf-8")


def read_note(path: Path):
    return frontmatter.load(path)


def list_notes() -> list[Path]:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(NOTES_DIR.rglob("*.md"))


def list_folders() -> list[Path]:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p for p in NOTES_DIR.rglob("*") if p.is_dir())


def create_folder(name: str, parent: str | None = None) -> Path:
    safe_parent = _clean_folder(parent)
    safe_name = _clean_folder(name)
    if len(safe_name.parts) != 1:
        raise ValueError("Folder name must be a single name")
    path = NOTES_DIR / safe_parent / safe_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative_folder(path: Path) -> str:
    parent = path.parent.relative_to(NOTES_DIR)
    return "" if str(parent) == "." else str(parent).replace("\\", "/")


def find_note(query: str) -> Path | None:
    """Find a note by title (exact, then substring) or filename.

    Uses the indexed metadata when available (fast at any vault size) and
    falls back to scanning files so it works before the first index run.
    """
    q = (query or "").strip()
    if not q:
        return None
    try:
        from brain import db as _db
        for hit in _db.find_by_title(q):
            p = Path(hit)
            if p.is_file():
                return p
        for hit, _title in _db.search_titles(q, limit=5):
            p = Path(hit)
            if p.is_file():
                return p
    except Exception:
        pass
    # File-scan fallback.
    ql = q.lower()
    scored: list[tuple[int, str, Path]] = []
    for p in list_notes():
        try:
            post = read_note(p)
        except Exception:
            continue
        title = str(post.get("title", p.stem))
        tl, stem = title.lower(), p.stem.lower()
        if tl == ql or stem == ql:
            return p
        if ql in tl:
            scored.append((0, title.lower(), p))
        elif ql in stem:
            scored.append((1, title.lower(), p))
    if scored:
        scored.sort(key=lambda s: (s[0], s[1]))
        return scored[0][2]
    return None


# ---------------------------------------------------------------------------
# Trash (soft delete with restore)
# ---------------------------------------------------------------------------

def _trash_dir() -> Path:
    d = _data_dir() / ".trash"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _trash_manifest_path() -> Path:
    return _trash_dir() / "trash.json"


def _read_manifest() -> dict:
    try:
        return json.loads(_trash_manifest_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_manifest(manifest: dict) -> None:
    _trash_manifest_path().write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def trash_note(path: Path) -> str:
    """Move a note to the trash. Returns the trash id for restoring."""
    try:
        title = str(read_note(path).get("title", path.stem))
    except Exception:
        title = path.stem
    trash_id = f"{int(time.time())}-{slugify(title)}"
    dest = _trash_dir() / f"{trash_id}.md"
    if dest.exists():
        dest = _trash_dir() / f"{trash_id}-{os.urandom(3).hex()}.md"
        trash_id = dest.stem
    shutil.move(str(path), str(dest))
    manifest = _read_manifest()
    manifest[trash_id] = {
        "original_path": str(path),
        "title": title,
        "trashed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_manifest(manifest)
    return trash_id


def list_trash() -> list[dict]:
    """Trashed notes, newest first."""
    manifest = _read_manifest()
    items = [
        {"trash_id": tid, **info, "exists": (_trash_dir() / f"{tid}.md").is_file()}
        for tid, info in manifest.items()
    ]
    items.sort(key=lambda i: i.get("trashed_at", ""), reverse=True)
    return items


def restore_note(trash_id: str) -> Path | None:
    """Restore a trashed note to its original location. Returns new path."""
    manifest = _read_manifest()
    info = manifest.get(trash_id)
    src = _trash_dir() / f"{trash_id}.md"
    if not info or not src.is_file():
        return None
    dest = Path(info["original_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest = dest.with_name(f"{dest.stem}-restored{dest.suffix}")
    shutil.move(str(src), str(dest))
    del manifest[trash_id]
    _write_manifest(manifest)
    return dest


def delete_trash_item(trash_id: str) -> bool:
    """Permanently delete one trashed note."""
    manifest = _read_manifest()
    if trash_id not in manifest:
        return False
    src = _trash_dir() / f"{trash_id}.md"
    try:
        src.unlink(missing_ok=True)
    except OSError:
        pass
    del manifest[trash_id]
    _write_manifest(manifest)
    return True


def empty_trash() -> int:
    """Permanently delete everything in the trash. Returns items removed."""
    manifest = _read_manifest()
    n = 0
    for trash_id in list(manifest):
        src = _trash_dir() / f"{trash_id}.md"
        try:
            src.unlink(missing_ok=True)
            n += 1
        except OSError:
            pass
    _write_manifest({})
    return n
