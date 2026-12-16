"""Read/write notes with YAML frontmatter and a rich-text HTML body.

Markdown notes from older versions remain supported. New/edited notes use
structured HTML as their canonical body so lists, formatting, colors and
engineering notation survive a save/reopen cycle exactly.
"""
import os
import re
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
    post = frontmatter.Post(content)
    post["title"] = title
    post["created"] = date.today().isoformat()
    post["tags"] = tags or []
    post["content_format"] = content_format
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return path


def update_note(path: Path, *, title: str, tags: list[str], content: str, content_format: str = "html") -> None:
    post = frontmatter.load(path)
    post["title"] = title
    post["tags"] = tags
    post["content_format"] = content_format
    post.content = content
    path.write_text(frontmatter.dumps(post), encoding="utf-8")


def read_note(path: Path):
    return frontmatter.load(path)


def list_notes() -> list[Path]:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(NOTES_DIR.rglob("*.md"))


def find_note(query: str) -> Path | None:
    """Find a note by exact filename/stem, then title, then partial match.
    Returns the first match (most recent filename first) or None."""
    q = query.strip().lower()
    if not q:
        return None
    notes = sorted(list_notes(), reverse=True)
    for p in notes:
        if p.name.lower() == q or p.stem.lower() == q:
            return p
    titled = [(p, str(read_note(p).get("title", p.stem)).lower()) for p in notes]
    for p, title in titled:
        if title == q:
            return p
    for p, title in titled:
        if q in title or q in p.stem.lower():
            return p
    return None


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
