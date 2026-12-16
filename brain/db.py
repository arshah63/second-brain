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
from brain.sanitize import MARK_END, MARK_START, marked_text_to_html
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
        conn.execute("DROP TABLE IF EXISTS chunk_vectors")
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute("DROP TABLE IF EXISTS chunks_fts")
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
    # Columns added in v0.6: note kind (note/pdf) and the stable note id.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(note_files)")}
    if "kind" not in cols:
        conn.execute("ALTER TABLE note_files ADD COLUMN kind TEXT NOT NULL DEFAULT 'note'")
    if "uid" not in cols:
        conn.execute("ALTER TABLE note_files ADD COLUMN uid TEXT NOT NULL DEFAULT ''")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_note_files_uid ON note_files(uid)")
    # Passage-level index: every note and PDF page split into chunks, each
    # with its own embedding (chunk_vectors.rowid = chunks.id) and FTS entry.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            ord INTEGER NOT NULL,
            page INTEGER,
            text TEXT NOT NULL,
            text_hash TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(embedding float[{dim}])")
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
        "text, path UNINDEXED, chunk_id UNINDEXED, tokenize='porter')"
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
    _delete_chunks(conn, path)
    conn.commit()
    conn.close()


def distance_to_similarity(distance: float) -> float:
    """Convert L2 distance between normalized vectors to cosine similarity (0-1ish)."""
    return max(0.0, 1.0 - (distance ** 2) / 2)


def similarity_to_distance(similarity: float) -> float:
    return (max(0.0, 2.0 - 2.0 * similarity)) ** 0.5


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
    # A note covering several topics has a diluted whole-note vector, so also
    # let its single best-matching passage speak for it.
    passage = passage_best(path)
    if passage:
        by_path = {p: [p, t, d] for p, t, d in candidates}
        titles = metas_for([p for p in passage if p not in by_path])
        for p, sim in passage.items():
            dist = similarity_to_distance(sim)
            if p in by_path:
                by_path[p][2] = min(by_path[p][2], dist)
            elif p in titles:
                by_path[p] = [p, titles[p]["title"], dist]
        candidates = [tuple(v) for v in by_path.values()]
    if not candidates:
        return []

    # Include the note itself: its folder must come from the same (relative)
    # source as the candidates', or the same-folder bonus never matches.
    folders = _folders_for([c[0] for c in candidates] + [path])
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
                     updated: str, folder: str, content_hash: str,
                     kind: str = "note", uid: str = "") -> None:
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO note_files(path, title, tags, created, updated, folder, content_hash, kind, uid)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            title=excluded.title, tags=excluded.tags, created=excluded.created,
            updated=excluded.updated, folder=excluded.folder, content_hash=excluded.content_hash,
            kind=excluded.kind, uid=excluded.uid
        """,
        (path, title, json.dumps(tags), created, updated, folder, content_hash, kind, uid),
    )
    conn.commit()
    conn.close()


def get_file_meta(path: str) -> dict | None:
    conn = get_connection()
    row = conn.execute(
        "SELECT path, title, tags, created, updated, folder, content_hash, kind, uid "
        "FROM note_files WHERE path = ?", (path,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "path": row[0], "title": row[1], "tags": json.loads(row[2]),
        "created": row[3], "updated": row[4], "folder": row[5], "content_hash": row[6],
        "kind": row[7], "uid": row[8],
    }


def get_meta_by_uid(uid: str) -> dict | None:
    if not uid:
        return None
    conn = get_connection()
    row = conn.execute("SELECT path FROM note_files WHERE uid = ? LIMIT 1", (uid,)).fetchone()
    conn.close()
    return get_file_meta(row[0]) if row else None


def list_files(folder: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
    """Paginated metadata listing, newest first. Never touches note files."""
    conn = get_connection()
    if folder:
        rows = conn.execute(
            "SELECT path, title, tags, created, updated, folder, kind FROM note_files "
            "WHERE folder = ? ORDER BY updated DESC, path LIMIT ? OFFSET ?",
            (folder, limit, offset),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT path, title, tags, created, updated, folder, kind FROM note_files "
            "ORDER BY updated DESC, path LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    conn.close()
    return [
        {"path": r[0], "title": r[1], "tags": json.loads(r[2]),
         "created": r[3], "updated": r[4], "folder": r[5], "kind": r[6]}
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
        _delete_chunks(conn, path)
    # Chunks can also outlive their note_files row (e.g. an interrupted index run).
    for (path,) in conn.execute("SELECT DISTINCT path FROM chunks").fetchall():
        if path not in live_paths:
            _delete_chunks(conn, path)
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
                   snippet(notes_fts, 2, ?, ?, '…', 16) AS snip
            FROM notes_fts
            JOIN note_files f ON f.path = notes_fts.path
            WHERE notes_fts MATCH ? AND f.folder = ?
            ORDER BY rank LIMIT ?
            """,
            (MARK_START, MARK_END, q, folder, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT f.path, f.title,
                   snippet(notes_fts, 2, ?, ?, '…', 16) AS snip
            FROM notes_fts
            JOIN note_files f ON f.path = notes_fts.path
            WHERE notes_fts MATCH ?
            ORDER BY rank LIMIT ?
            """,
            (MARK_START, MARK_END, q, limit),
        ).fetchall()
    conn.close()
    # The snippet is note/PDF text: escape it, then add the highlight tags.
    return [{"path": r[0], "title": r[1], "snippet": marked_text_to_html(r[2])} for r in rows]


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


# ---------------------------------------------------------------------------
# Passage-level (chunk) index
# ---------------------------------------------------------------------------

def _delete_chunks(conn, path: str) -> None:
    ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE path = ?", (path,))]
    for cid in ids:
        conn.execute("DELETE FROM chunk_vectors WHERE rowid = ?", (cid,))
    conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
    conn.execute("DELETE FROM chunks WHERE path = ?", (path,))


def has_chunks(path: str) -> bool:
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM chunks WHERE path = ? LIMIT 1", (path,)).fetchone()
    conn.close()
    return row is not None


def _unpack(blob) -> list[float]:
    return list(struct.unpack(f"{get_embedding_dim()}f", blob))


def existing_chunk_vectors(path: str) -> dict[str, list[float]]:
    """{text_hash: vector} for a note's current chunks, so re-indexing an
    edited note (or a PDF whose notes changed) only embeds what's new."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT c.text_hash, v.embedding FROM chunks c JOIN chunk_vectors v ON v.rowid = c.id WHERE c.path = ?",
        (path,),
    ).fetchall()
    conn.close()
    return {h: _unpack(blob) for h, blob in rows}


def replace_chunks(path: str, chunks: list[dict]) -> None:
    """Swap a note's chunks for new ones. Each chunk: ord, page, text, text_hash, vector."""
    conn = get_connection()
    _delete_chunks(conn, path)
    for c in chunks:
        cur = conn.execute(
            "INSERT INTO chunks(path, ord, page, text, text_hash) VALUES (?, ?, ?, ?, ?)",
            (path, c["ord"], c.get("page"), c["text"], c["text_hash"]),
        )
        cid = cur.lastrowid
        conn.execute("INSERT INTO chunk_vectors(rowid, embedding) VALUES (?, ?)",
                     (cid, sqlite_vec.serialize_float32(c["vector"])))
        conn.execute("INSERT INTO chunks_fts(text, path, chunk_id) VALUES (?, ?, ?)", (c["text"], path, cid))
    conn.commit()
    conn.close()


def chunk_count(path: str) -> int:
    conn = get_connection()
    n = conn.execute("SELECT COUNT(*) FROM chunks WHERE path = ?", (path,)).fetchone()[0]
    conn.close()
    return n


def chunks_for(path: str) -> list[dict]:
    """A note's chunks with vectors, in reading order."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT c.id, c.ord, c.page, c.text, v.embedding FROM chunks c "
        "JOIN chunk_vectors v ON v.rowid = c.id WHERE c.path = ? ORDER BY c.ord",
        (path,),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "ord": r[1], "page": r[2], "text": r[3], "vector": _unpack(r[4])} for r in rows]


def knn_chunks(query_vector: list[float], k: int = 50) -> list[dict]:
    """Nearest passages across every note and PDF, best first."""
    k = max(1, min(int(k), 4000))
    conn = get_connection()
    rows = conn.execute(
        f"""
        SELECT c.id, c.path, c.page, c.text, v.distance
        FROM chunk_vectors v JOIN chunks c ON c.id = v.rowid
        WHERE v.embedding MATCH ? AND k = {k}
        ORDER BY v.distance
        """,
        (sqlite_vec.serialize_float32(query_vector),),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "path": r[1], "page": r[2], "text": r[3],
             "similarity": distance_to_similarity(r[4])} for r in rows]


def search_chunks_fts(query: str, limit: int = 50) -> list[dict]:
    """Keyword search at passage level (BM25-ranked)."""
    q = _fts_query(query)
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT c.id, c.path, c.page, c.text FROM chunks_fts "
            "JOIN chunks c ON c.id = chunks_fts.chunk_id "
            "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (q, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    conn.close()
    return [{"id": r[0], "path": r[1], "page": r[2], "text": r[3]} for r in rows]


def metas_for(paths: list[str]) -> dict[str, dict]:
    """{path: {title, folder, kind, uid}} for many notes in one query."""
    if not paths:
        return {}
    conn = get_connection()
    out = {}
    unique = list(dict.fromkeys(paths))
    for i in range(0, len(unique), 500):
        part = unique[i:i + 500]
        placeholders = ",".join("?" for _ in part)
        for r in conn.execute(
            f"SELECT path, title, folder, kind, uid FROM note_files WHERE path IN ({placeholders})", part
        ):
            out[r[0]] = {"title": r[1], "folder": r[2], "kind": r[3], "uid": r[4]}
    conn.close()
    return out


def passage_best(path: str, k: int = 30, max_chunks: int = 12) -> dict[str, float]:
    """{other_path: best passage-to-passage similarity} for a note's passages.
    Long documents are sampled evenly so the whole PDF is represented."""
    chunks = chunks_for(path)
    if len(chunks) > max_chunks:
        step = len(chunks) / max_chunks
        chunks = [chunks[int(i * step)] for i in range(max_chunks)]
    best: dict[str, float] = {}
    for c in chunks:
        for hit in knn_chunks(c["vector"], k=k):
            p = hit["path"]
            if p != path and hit["similarity"] > best.get(p, -1.0):
                best[p] = hit["similarity"]
    return best
