"""Resurface old notes related to recently added/edited ones.

The connection engine (db.find_related) only fires at the moment you add or
open a note. This module closes the gap: it looks at what you've touched
recently and reminds you of older, related notes you might not think to
revisit on your own — so connections compound over time instead of only
surfacing once.
"""
from pathlib import Path

from brain import db, storage


def get_recent_notes(days: int = 7) -> list[Path]:
    """Notes updated within the last `days` days, based on the frontmatter
    `updated` timestamp (not file mtime, which restores/sync tools corrupt).
    """
    from brain import indexer
    indexer.sync_all()  # make sure the metadata cache is warm
    recent = db.get_recent_updated(days=days)
    # Fall back to mtime for notes that predate the `updated` field.
    if not recent:
        import time
        cutoff = time.time() - (days * 86400)
        recent = [str(p) for p in storage.list_notes() if p.stat().st_mtime >= cutoff]
    return [Path(p) for p in recent if Path(p).is_file()]


def resurface(days: int = 7, top_k: int = 3, min_similarity: float = 0.35) -> dict:
    """For each recently touched note, find older related notes (ones NOT
    part of the recent set). Returns {old_note_path: [(recent_note_path, recent_title, similarity), ...]}
    ordered by best similarity first, so each old note shows why it resurfaced.
    """
    recent = get_recent_notes(days)
    recent_paths = {str(p) for p in recent}

    surfaced: dict[str, list[tuple[str, str, float]]] = {}

    for recent_path in recent:
        related = db.find_related(str(recent_path), top_k=top_k * 3, min_similarity=min_similarity)
        post = storage.read_note(recent_path)
        recent_title = post.get("title", recent_path.stem)

        count_for_this = 0
        for old_path, old_title, similarity in related:
            if old_path in recent_paths:
                continue  # skip notes that are themselves part of the recent batch
            if count_for_this >= top_k:
                break
            surfaced.setdefault(old_path, []).append((str(recent_path), recent_title, similarity))
            count_for_this += 1

    return surfaced
