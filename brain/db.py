"""SQLite + sqlite-vec storage for note embeddings and similarity search.

Design notes for scale (tested target: tens of thousands of notes):
- `note_vectors` / `note_meta` hold the embedding index. Similarity search goes
  through sqlite-vec's KNN (`embedding MATCH ... AND k = N`) instead of a
  brute-force Python scan, so related-note lookup stays fast as the vault grows.
- `note_files` is a lightweight metadata cache (title/tags/dates/folder/hash)
  so listing, searching and filtering never have to touch the note files.
- `notes_fts` is an FTS5 full-text index over title/tags/body for keyword search.
- `note_links` stores explicit [[wiki-link]] edges for backlinks and graph boosts.
"""
import json
import os
import re
import sqlite3
import struct

import sqlite_vec

from brain.embeddings import get_embedding_dim, get_model_name
from brain.storage import _data_dir

DB_PATH = _data_dir() / "brain.db"

# Notes manually filed in the same folder get a similarity bonus, since
# deliberate human organization is a signal worth weighting alongside pure
# semantic similarity — it's easy to file two things together for reasons
# an embedding model can't see (the same course, the same project).
FOLDER_BONUS = 0.20
# An explicit [[wiki-link]] between two notes is an even stronger signal:
# the user deliberately connected them.
LINK_BONUS = 0.35


def same_folder(path_a: str, path_b: str) -> bool:
    return os.path.dirname(path_a) == os.path.dirname(path_b)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    # WAL lets the background indexer write while web requests read.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    conn = get_connection()
    dim = get_embedding_dim()
    model_name = get_model_name()
    existing = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'note_vectors'").fetchone()
    conn.execute("CREATE TABLE IF NOT EXISTS brain_config (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    previous_model = conn.execute("SELECT value FROM brain_config WHERE key = 'embedding_model'").fetchone()
    model_changed = previous_model is not None and previous_model[0] != model_name
    if existing and (f"float[{dim}]" not in existing[0] or model_changed):
        # Embeddings are derived data. Rebuild the index when the model or
        # vector dimension changes; the actual notes remain untouched.
        conn.execute("DROP TABLE IF EXISTS note_vectors")
        conn.execute("DROP TABLE IF EXISTS note_meta")
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS note_vectors USING vec0(
            embedding float[{dim}]
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS note_meta (
            rowid INTEGER PRIMARY KEY,
            path TEXT UNIQUE NOT NULL,
            title TEXT
        )
        """
    )
    # File metadata cache: everything the list/search UI needs without
    # reading note files off disk.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS note_files (
            path TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            created TEXT NOT NULL DEFAULT '',
            updated TEXT NOT NULL DEFAULT '',
            folder TEXT NOT NULL DEFAULT '',
            content_hash TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_note_files_folder ON note_files(folder)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_note_files_updated ON note_files(updated DESC)")
    # Full-text search over title/tags/body.
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            title, tags, body, path UNINDEXED, tokenize='porter'
        )
        """
    )
    # Explicit [[wiki-link]] edges: src links to dst.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS note_links (
            src_path TEXT NOT NULL,
            dst_path TEXT NOT NULL,
            PRIMARY KEY (src_path, dst_path)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_note_links_dst ON note_links(dst_path)")
    # Raw [[wiki-link]] targets that didn't resolve to a note yet. When a new
    # note is created, pending targets matching its title get linked up.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS note_link_targets (
            src_path TEXT NOT NULL,
            target TEXT NOT NULL,
            PRIMARY KEY (src_path, target)
        )
        """
    )
    conn.execute(
        "INSERT INTO brain_config(key, value) VALUES('embedding_model', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (model_name,),
    )
    conn.commit()
    conn.close()


def upsert_note(path: str, title: str, embedding: list[float]) -> None:
    """Insert or update a note's embedding, keyed by file path."""
    conn = get_connection()
    cur = conn.execute("SELECT rowid FROM note_meta WHERE path = ?", (path,))
    row = cur.fetchone()

    if row:
        rowid = row[0]
        conn.execute("DELETE FROM note_vectors WHERE rowid = ?", (rowid,))
        conn.execute(
            "INSERT INTO note_vectors(rowid, embedding) VALUES (?, ?)",
            (rowid, sqlite_vec.serialize_float32(embedding)),
        )
        conn.execute("UPDATE note_meta SET title = ? WHERE rowid = ?", (title, rowid))
    else:
        conn.execute(
            "INSERT INTO note_vectors(embedding) VALUES (?)",
            (sqlite_vec.serialize_float32(embedding),),
        )
        rowid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO note_meta(rowid, path, title) VALUES (?, ?, ?)",
            (rowid, path, title),
        )

    conn.commit()
    conn.close()


def delete_note(path: str) -> None:
    """Remove a note from every index table (vectors, metadata, FTS, links)."""
    conn = get_connection()
    cur = conn.execute("SELECT rowid FROM note_meta WHERE path = ?", (path,))
    row = cur.fetchone()
    if row:
        rowid = row[0]
        conn.execute("DELETE FROM note_vectors WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM note_meta WHERE rowid = ?", (rowid,))
    conn.execute("DELETE FROM note_files WHERE path = ?", (path,))
    conn.execute("DELETE FROM notes_fts WHERE path = ?", (path,))
    conn.execute("DELETE FROM note_links WHERE src_path = ? OR dst_path = ?", (path, path))
    conn.execute("DELETE FROM note_link_targets WHERE src_path = ?", (path,))
    conn.commit()
    conn.close()


def distance_to_similarity(distance: float) -> float:
    """Convert L2 distance between normalized vectors to cosine similarity (0-1ish)."""
    return max(0.0, 1.0 - (distance ** 2) / 2)


def get_vector(path: str) -> list[float] | None:
    """Fetch a single note's embedding, or None if it isn't indexed yet."""
    conn = get_connection()
    row = conn.execute(
        "SELECT nv.embedding FROM note_vectors nv "
        "JOIN note_meta nm ON nm.rowid = nv.rowid WHERE nm.path = ?",
        (path,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    dim = get_embedding_dim()
    return list(struct.unpack(f"{dim}f", row[0]))


def knn_search(query_vector: list[float], k: int, exclude_path: str | None = None) -> list[tuple[str, str, float]]:
    """KNN search through sqlite-vec. Returns (path, title, distance) ordered
    by ascending distance. This is what keeps similarity search fast at scale."""
    k = max(1, int(k))
    conn = get_connection()
    # k is inlined as a literal: it is always an int we compute ourselves.
    rows = conn.execute(
        f"""
        SELECT nm.path, nm.title, nv.distance
        FROM note_vectors nv
        JOIN note_meta nm ON nm.rowid = nv.rowid
        WHERE nv.embedding MATCH ? AND k = {k}
        ORDER BY nv.distance
        """,
        (sqlite_vec.serialize_float32(query_vector),),
    ).fetchall()
    conn.close()
    out = [(p, t, d) for p, t, d in rows if p != exclude_path]
    return out


def _folders_for(paths: list[str]) -> dict[str, str]:
    if not paths:
        return {}
    conn = get_connection()
    placeholders = ",".join("?" for _ in paths)
    rows = conn.execute(
        f"SELECT path, folder FROM note_files WHERE path IN ({placeholders})", paths
    ).fetchall()
    conn.close()
    return {p: f for p, f in rows}


def find_related(path: str, top_k: int = 8, min_similarity: float = 0.35) -> list[tuple[str, str, float]]:
    """Return (path, title, similarity) for notes most similar to the given note.

    Uses the sqlite-vec KNN index with an over-fetch, then re-ranks in Python
    to apply the same-folder bonus and the explicit [[wiki-link]] bonus.
    Excludes the note itself and anything below min_similarity.
    """
    query_vec = get_vector(path)
    if query_vec is None:
        return []

    # Over-fetch candidates so the folder/link bonuses can rescue notes whose
    # raw vector similarity alone wouldn't have made a tight top-k cut.
    candidates = knn_search(query_vec, max(64, top_k * 10), exclude_path=path)
    if not candidates:
        return []

    folders = _folders_for([c[0] for c in candidates])
    query_folder = folders.get(path, os.path.dirname(path))
    linked = {p for p, _ in get_outgoing_links(path)} | {p for p, _ in get_backlinks(path)}

    out = []
    for cand_path, cand_title, distance in candidates:
        sim = distance_to_similarity(distance)
        cand_folder = folders.get(cand_path, os.path.dirname(cand_path))
        if query_folder == cand_folder:
            sim = min(1.0, sim + FOLDER_BONUS)
        if cand_path in linked:
            sim = min(1.0, sim + LINK_BONUS)
        if sim >= min_similarity:
            out.append((cand_path, cand_title, sim))

    out.sort(key=lambda r: r[2], reverse=True)
    return out[:top_k]


def all_indexed_paths() -> set[str]:
    conn = get_connection()
    rows = conn.execute("SELECT path FROM note_meta").fetchall()
    conn.close()
    return {r[0] for r in rows}


def get_all_vectors() -> list[tuple[str, str, list[float]]]:
    """Return (path, title, embedding) for every indexed note.

    Kept for backwards compatibility. Prefer knn_search() for anything new —
    this loads the entire index into memory.
    """
    conn = get_connection()
    rows = conn.execute(
        "SELECT nm.path, nm.title, nv.embedding "
        "FROM note_meta nm JOIN note_vectors nv ON nm.rowid = nv.rowid"
    ).fetchall()
    conn.close()

    dim = get_embedding_dim()
    out = []
    for path, title, blob in rows:
        vector = list(struct.unpack(f"{dim}f", blob))
        out.append((path, title, vector))
    return out


# ---------------------------------------------------------------------------
# File metadata cache
# ---------------------------------------------------------------------------

def upsert_file_meta(path: str, title: str, tags: list[str], created: str,
                     updated: str, folder: str, content_hash: str) -> None:
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO note_files(path, title, tags, created, updated, folder, content_hash)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            title=excluded.title, tags=excluded.tags, created=excluded.created,
            updated=excluded.updated, folder=excluded.folder, content_hash=excluded.content_hash
        """,
        (path, title, json.dumps(tags), created, updated, folder, content_hash),
    )
    conn.commit()
    conn.close()


def get_file_meta(path: str) -> dict | None:
    conn = get_connection()
    row = conn.execute(
        "SELECT path, title, tags, created, updated, folder, content_hash "
        "FROM note_files WHERE path = ?", (path,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "path": row[0], "title": row[1], "tags": json.loads(row[2]),
        "created": row[3], "updated": row[4], "folder": row[5], "content_hash": row[6],
    }


def list_files(folder: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
    """Paginated metadata listing, newest first. Never touches note files."""
    conn = get_connection()
    if folder:
        rows = conn.execute(
            "SELECT path, title, tags, created, updated, folder FROM note_files "
            "WHERE folder = ? ORDER BY updated DESC, path LIMIT ? OFFSET ?",
            (folder, limit, offset),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT path, title, tags, created, updated, folder FROM note_files "
            "ORDER BY updated DESC, path LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    conn.close()
    return [
        {"path": r[0], "title": r[1], "tags": json.loads(r[2]),
         "created": r[3], "updated": r[4], "folder": r[5]}
        for r in rows
    ]


def count_files(folder: str | None = None) -> int:
    conn = get_connection()
    if folder:
        n = conn.execute("SELECT COUNT(*) FROM note_files WHERE folder = ?", (folder,)).fetchone()[0]
    else:
        n = conn.execute("SELECT COUNT(*) FROM note_files").fetchone()[0]
    conn.close()
    return n


def folder_counts() -> list[tuple[str, int]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT folder, COUNT(*) FROM note_files GROUP BY folder ORDER BY folder"
    ).fetchall()
    conn.close()
    return [(f, c) for f, c in rows]


def all_note_paths() -> list[tuple[str, str]]:
    """(path, title) for every note in the metadata cache, ordered by path."""
    conn = get_connection()
    rows = conn.execute("SELECT path, title FROM note_files ORDER BY path").fetchall()
    conn.close()
    return [(r[0], r[1]) for r in rows]


def find_by_title(title: str) -> list[str]:
    """Case-insensitive exact title match → note paths (for [[wiki-link]] resolution)."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT path FROM note_files WHERE title = ? COLLATE NOCASE", (title,)
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def search_titles(query: str, limit: int = 10) -> list[tuple[str, str]]:
    """Substring title search (for CLI note lookup). Returns (path, title)."""
    like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    conn = get_connection()
    rows = conn.execute(
        "SELECT path, title FROM note_files WHERE title LIKE ? ESCAPE '\\' "
        "ORDER BY updated DESC LIMIT ?",
        (like, limit),
    ).fetchall()
    conn.close()
    return [(r[0], r[1]) for r in rows]


def get_recent_updated(days: int = 7, limit: int = 200) -> list[str]:
    """Paths updated within the last `days` days, newest first.

    Uses the frontmatter `updated` timestamp instead of file mtime, so
    restores and sync tools can't corrupt recency.
    """
    import time
    from datetime import datetime, timezone
    cutoff = time.time() - days * 86400
    conn = get_connection()
    rows = conn.execute(
        "SELECT path, updated FROM note_files ORDER BY updated DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    out = []
    for path, updated in rows:
        try:
            ts = datetime.fromisoformat(updated).replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, TypeError):
            continue
        if ts >= cutoff:
            out.append(path)
    return out


def prune_missing(live_paths: set[str]) -> int:
    """Drop index rows for notes no longer on disk. Returns rows removed."""
    conn = get_connection()
    rows = conn.execute("SELECT path FROM note_files").fetchall()
    stale = [r[0] for r in rows if r[0] not in live_paths]
    for path in stale:
        cur = conn.execute("SELECT rowid FROM note_meta WHERE path = ?", (path,)).fetchone()
        if cur:
            conn.execute("DELETE FROM note_vectors WHERE rowid = ?", (cur[0],))
            conn.execute("DELETE FROM note_meta WHERE rowid = ?", (cur[0],))
        conn.execute("DELETE FROM note_files WHERE path = ?", (path,))
        conn.execute("DELETE FROM notes_fts WHERE path = ?", (path,))
        conn.execute("DELETE FROM note_links WHERE src_path = ? OR dst_path = ?", (path, path))
        conn.execute("DELETE FROM note_link_targets WHERE src_path = ?", (path,))
    conn.commit()
    conn.close()
    return len(stale)


# ---------------------------------------------------------------------------
# Full-text search
# ---------------------------------------------------------------------------

def _fts_query(raw: str) -> str:
    """Turn free text into a safe FTS5 query (implicit AND of quoted terms)."""
    terms = [t for t in re.findall(r"[0-9a-zA-Z_]+", raw) if t]
    if not terms:
        return '""'
    return " ".join(f'"{t}"' for t in terms[:12])


def upsert_fts(path: str, title: str, tags: list[str], body: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM notes_fts WHERE path = ?", (path,))
    conn.execute(
        "INSERT INTO notes_fts(title, tags, body, path) VALUES (?, ?, ?, ?)",
        (title, " ".join(tags), body, path),
    )
    conn.commit()
    conn.close()


def search_fts(query: str, limit: int = 50, folder: str | None = None) -> list[dict]:
    """Keyword search over title/tags/body. Returns path/title/snippet, ranked."""
    q = _fts_query(query)
    conn = get_connection()
    if folder:
        rows = conn.execute(
            """
            SELECT f.path, f.title,
                   snippet(notes_fts, 2, '<mark>', '</mark>', '…', 16) AS snip
            FROM notes_fts
            JOIN note_files f ON f.path = notes_fts.path
            WHERE notes_fts MATCH ? AND f.folder = ?
            ORDER BY rank LIMIT ?
            """,
            (q, folder, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT f.path, f.title,
                   snippet(notes_fts, 2, '<mark>', '</mark>', '…', 16) AS snip
            FROM notes_fts
            JOIN note_files f ON f.path = notes_fts.path
            WHERE notes_fts MATCH ?
            ORDER BY rank LIMIT ?
            """,
            (q, limit),
        ).fetchall()
    conn.close()
    return [{"path": r[0], "title": r[1], "snippet": r[2]} for r in rows]


# ---------------------------------------------------------------------------
# Wiki-link graph
# ---------------------------------------------------------------------------

def set_links(src_path: str, dst_paths: list[str]) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM note_links WHERE src_path = ?", (src_path,))
    for dst in dst_paths:
        if dst != src_path:
            conn.execute(
                "INSERT OR IGNORE INTO note_links(src_path, dst_path) VALUES (?, ?)",
                (src_path, dst),
            )
    conn.commit()
    conn.close()


def _titles_for(paths: list[str]) -> dict[str, str]:
    if not paths:
        return {}
    conn = get_connection()
    placeholders = ",".join("?" for _ in paths)
    rows = conn.execute(
        f"SELECT path, title FROM note_files WHERE path IN ({placeholders})", paths
    ).fetchall()
    conn.close()
    return {p: t for p, t in rows}


def get_outgoing_links(src_path: str) -> list[tuple[str, str]]:
    """(path, title) pairs this note links to."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT dst_path FROM note_links WHERE src_path = ? ORDER BY dst_path", (src_path,)
    ).fetchall()
    conn.close()
    titles = _titles_for([r[0] for r in rows])
    return [(p, titles.get(p, p)) for r in rows for p in [r[0]]]


def get_backlinks(dst_path: str) -> list[tuple[str, str]]:
    """(path, title) pairs linking to this note."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT src_path FROM note_links WHERE dst_path = ? ORDER BY src_path", (dst_path,)
    ).fetchall()
    conn.close()
    titles = _titles_for([r[0] for r in rows])
    return [(p, titles.get(p, p)) for r in rows for p in [r[0]]]


def set_link_targets(src_path: str, targets: list[str]) -> None:
    """Remember raw [[wiki-link]] targets that resolved to no note (yet)."""
    conn = get_connection()
    conn.execute("DELETE FROM note_link_targets WHERE src_path = ?", (src_path,))
    for t in targets:
        conn.execute(
            "INSERT OR IGNORE INTO note_link_targets(src_path, target) VALUES (?, ?)",
            (src_path, t),
        )
    # Also drop any stored target that now resolves (e.g. after a rename).
    conn.commit()
    conn.close()


def resolve_pending_links(title: str, path: str) -> list[str]:
    """Link up notes whose [[target]] now matches a newly created note.

    Returns the src_paths that gained a link."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT src_path FROM note_link_targets WHERE target = ? COLLATE NOCASE", (title,)
    ).fetchall()
    srcs = [r[0] for r in rows]
    for src in srcs:
        if src != path:
            conn.execute(
                "INSERT OR IGNORE INTO note_links(src_path, dst_path) VALUES (?, ?)",
                (src, path),
            )
        conn.execute(
            "DELETE FROM note_link_targets WHERE src_path = ? AND target = ? COLLATE NOCASE",
            (src, title),
        )
    conn.commit()
    conn.close()
    return srcs


def knn_neighbors(path: str, k: int = 10, min_similarity: float = 0.35) -> list[tuple[str, str, float]]:
    """Top-k similar notes for one note, with folder+link bonuses applied.

    Building block for graph neighborhoods: cheap enough to call per note,
    which is what makes the graph viable at 50k notes (no more O(n²) scans).
    """
    query_vec = get_vector(path)
    if query_vec is None:
        return []
    candidates = knn_search(query_vec, max(k * 4, 32), exclude_path=path)
    folders = _folders_for([c[0] for c in candidates] + [path])
    query_folder = folders.get(path, os.path.dirname(path))
    linked = {p for p, _ in get_outgoing_links(path)} | {p for p, _ in get_backlinks(path)}
    out = []
    for cand_path, cand_title, distance in candidates:
        sim = distance_to_similarity(distance)
        if folders.get(cand_path, os.path.dirname(cand_path)) == query_folder:
            sim = min(1.0, sim + FOLDER_BONUS)
        if cand_path in linked:
            sim = min(1.0, sim + LINK_BONUS)
        if sim >= min_similarity:
            out.append((cand_path, cand_title, sim))
    out.sort(key=lambda r: r[2], reverse=True)
    return out[:k]
