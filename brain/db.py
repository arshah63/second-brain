"""SQLite + sqlite-vec storage for note embeddings and similarity search."""
import os
import sqlite3

import sqlite_vec

from brain.embeddings import get_embedding_dim, get_model_name
from brain.storage import _data_dir

DB_PATH = _data_dir() / "brain.db"

# Notes manually filed in the same folder get a similarity bonus, since
# deliberate human organization is a signal worth weighting alongside pure
# semantic similarity — it's easy to file two things together for reasons
# an embedding model can't see (the same course, the same project).
FOLDER_BONUS = 0.20


def same_folder(path_a: str, path_b: str) -> bool:
    return os.path.dirname(path_a) == os.path.dirname(path_b)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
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
    conn = get_connection()
    cur = conn.execute("SELECT rowid FROM note_meta WHERE path = ?", (path,))
    row = cur.fetchone()
    if row:
        rowid = row[0]
        conn.execute("DELETE FROM note_vectors WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM note_meta WHERE rowid = ?", (rowid,))
        conn.commit()
    conn.close()


def distance_to_similarity(distance: float) -> float:
    """Convert L2 distance between normalized vectors to cosine similarity (0-1ish)."""
    return max(0.0, 1.0 - (distance ** 2) / 2)


def find_related(path: str, top_k: int = 8, min_similarity: float = 0.35) -> list[tuple[str, str, float]]:
    """Return (path, title, similarity) for notes most similar to the given note,
    boosted for notes filed in the same folder. Higher similarity = more
    related. Excludes the note itself and anything below min_similarity.

    Scores over every note directly (not just an ANN-truncated candidate
    set) so a same-folder note can never be missed just because its raw
    vector similarity alone wouldn't have made the cut — the whole point of
    the folder bonus is to rescue exactly that case. Personal note vaults
    are small enough (hundreds to low thousands of notes) that this is fast.
    """
    vectors = get_all_vectors()
    query_vec = None
    for p, _, v in vectors:
        if p == path:
            query_vec = v
            break
    if query_vec is None:
        return []

    out = []
    for p, t, v in vectors:
        if p == path:
            continue
        sim = sum(x * y for x, y in zip(query_vec, v))  # cosine, vectors are unit-normalized
        if same_folder(path, p):
            sim = min(1.0, sim + FOLDER_BONUS)
        if sim >= min_similarity:
            out.append((p, t, sim))

    out.sort(key=lambda r: r[2], reverse=True)
    return out[:top_k]


def all_indexed_paths() -> set[str]:
    conn = get_connection()
    rows = conn.execute("SELECT path FROM note_meta").fetchall()
    conn.close()
    return {r[0] for r in rows}


def get_all_vectors() -> list[tuple[str, str, list[float]]]:
    """Return (path, title, embedding) for every indexed note."""
    import struct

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
