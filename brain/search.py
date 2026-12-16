"""Search that understands meaning, and explanations for connections.

- hybrid_search: keyword (FTS5) and meaning (passage embeddings) results
  merged with reciprocal rank fusion, so "how does salt affect screening"
  finds the Debye-length note even though it never says "salt".
- explain: the passage pairs that make two notes related.
- related_pdf_passages: specific PDF pages that relate to a note.
- retrieve: the best passages for a question (used by Ask).

Thresholds were calibrated on all-MiniLM-L6-v2 with real engineering text:
unrelated passages mostly score below 0.2, clearly related ones above 0.35.
"""
import re

import numpy as np

from brain import db
from brain.embeddings import embed
from brain.sanitize import excerpt_html

RRF_K = 60
SEARCH_MIN_SIM = 0.30     # a passage must be at least this close to count as a "meaning" match
EXPLAIN_MIN_SIM = 0.30    # weaker passage pairs aren't shown as an explanation
RELATED_PAGE_MIN_SIM = 0.45
ASK_MIN_SIM = 0.20


def _terms(query: str) -> list[str]:
    return [t for t in re.findall(r"[0-9A-Za-z_]+", query or "") if len(t) >= 2]


def _embed_query(query: str):
    try:
        return embed(query)
    except Exception:
        return None  # model unavailable: keyword search still works


def hybrid_search(query: str, limit: int = 30, folder: str | None = None) -> list[dict]:
    """Ranked results: {path, title, kind, folder, snippet (html), page, match, score}."""
    query = (query or "").strip()
    if not query:
        return []
    terms = _terms(query)
    keyword = db.search_fts(query, limit=100, folder=folder)

    # Passage-level keyword hits tell us *which page* of a PDF matched.
    kw_pages: dict[str, int | None] = {}
    for c in db.search_chunks_fts(query, limit=200):
        kw_pages.setdefault(c["path"], c["page"])

    meaning: list[dict] = []
    seen = set()
    qv = _embed_query(query)
    if qv is not None:
        for c in db.knn_chunks(qv, k=200):
            if c["similarity"] < SEARCH_MIN_SIM:
                break
            if c["path"] not in seen:
                seen.add(c["path"])
                meaning.append(c)

    metas = db.metas_for([h["path"] for h in keyword] + [c["path"] for c in meaning])
    if folder:
        meaning = [c for c in meaning if metas.get(c["path"], {}).get("folder") == folder]

    scores: dict[str, float] = {}
    for rank, hit in enumerate(keyword):
        scores[hit["path"]] = scores.get(hit["path"], 0.0) + 1.0 / (RRF_K + rank)
    for rank, c in enumerate(meaning):
        scores[c["path"]] = scores.get(c["path"], 0.0) + 1.0 / (RRF_K + rank)

    kw_by_path = {h["path"]: h for h in keyword}
    sem_by_path = {c["path"]: c for c in meaning}
    results = []
    for path, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]:
        meta = metas.get(path)
        if not meta:
            continue
        kw, sem = kw_by_path.get(path), sem_by_path.get(path)
        if kw and sem:
            match = "both"
        else:
            match = "keyword" if kw else "meaning"
        if kw:
            snippet, page = kw["snippet"], kw_pages.get(path)
        else:
            snippet, page = excerpt_html(sem["text"], terms), sem["page"]
        results.append({
            "path": path, "title": meta["title"], "kind": meta["kind"], "folder": meta["folder"],
            "snippet": snippet, "page": page, "match": match, "score": score,
            "similarity": sem["similarity"] if sem else None,
        })
    return results


def _pairs(a_chunks: list[dict], b_chunks: list[dict], top: int) -> list[tuple[int, int, float]]:
    """Best (a, b, sim) passage pairs, each passage used at most once."""
    if not a_chunks or not b_chunks:
        return []
    A = np.array([c["vector"] for c in a_chunks], dtype=np.float32)
    B = np.array([c["vector"] for c in b_chunks], dtype=np.float32)
    S = A @ B.T
    out, used_a, used_b = [], set(), set()
    for flat in np.argsort(-S, axis=None):
        i, j = divmod(int(flat), S.shape[1])
        if i in used_a or j in used_b:
            continue
        out.append((i, j, float(S[i, j])))
        used_a.add(i)
        used_b.add(j)
        if len(out) >= top:
            break
    return out


def explain(path_a: str, path_b: str, top: int = 2) -> list[dict]:
    """Why are these two notes related? The passages that match best."""
    a_chunks = db.chunks_for(path_a)
    if db.chunk_count(path_b) <= 600:
        b_chunks = db.chunks_for(path_b)
    else:
        # A long PDF: only compare against its passages nearest to this note.
        ids = set()
        for a in a_chunks[:10]:
            ids.update(c["id"] for c in db.knn_chunks(a["vector"], k=300) if c["path"] == path_b)
        b_chunks = [c for c in db.chunks_for(path_b) if c["id"] in ids]
    out = []
    for i, j, sim in _pairs(a_chunks, b_chunks, top):
        if sim < EXPLAIN_MIN_SIM:
            continue
        out.append({"a": a_chunks[i]["text"], "b": b_chunks[j]["text"],
                    "b_page": b_chunks[j]["page"], "similarity": sim})
    return out


def related_pdf_passages(path: str, k: int = 5) -> list[dict]:
    """PDF pages that relate to a note: {path, title, page, text, similarity}."""
    best: dict[tuple[str, int], dict] = {}
    for a in db.chunks_for(path)[:12]:
        for c in db.knn_chunks(a["vector"], k=60):
            if c["path"] == path or c["page"] is None or c["similarity"] < RELATED_PAGE_MIN_SIM:
                continue
            key = (c["path"], c["page"])
            if key not in best or c["similarity"] > best[key]["similarity"]:
                best[key] = c
    if not best:
        return []
    metas = db.metas_for([p for p, _ in best])
    ranked = sorted(best.values(), key=lambda c: c["similarity"], reverse=True)
    out, per_pdf = [], {}
    for c in ranked:
        meta = metas.get(c["path"])
        if not meta or meta["kind"] != "pdf" or per_pdf.get(c["path"], 0) >= 2:
            continue
        per_pdf[c["path"]] = per_pdf.get(c["path"], 0) + 1
        out.append({"path": c["path"], "title": meta["title"], "page": c["page"],
                    "text": c["text"], "similarity": c["similarity"]})
        if len(out) >= k:
            break
    return out


def retrieve(question: str, k: int = 8, scope_path: str | None = None, per_source: int = 3) -> list[dict]:
    """Best passages to answer a question: {id, path, page, text, similarity}.

    Combines meaning and keyword matches (reciprocal rank fusion) and caps
    passages per note so one long PDF can't crowd out everything else.
    """
    qv = _embed_query(question)
    candidates: dict[int, dict] = {}
    scores: dict[int, float] = {}

    if scope_path:
        chunks = db.chunks_for(scope_path)
        if qv is not None and chunks:
            sims = np.array([c["vector"] for c in chunks], dtype=np.float32) @ np.array(qv, dtype=np.float32)
            order = np.argsort(-sims)
            for rank, idx in enumerate(order[:60]):
                c = dict(chunks[int(idx)], similarity=float(sims[int(idx)]))
                c.pop("vector", None)
                c["path"] = scope_path
                candidates[c["id"]] = c
                scores[c["id"]] = 1.0 / (RRF_K + rank)
    elif qv is not None:
        for rank, c in enumerate(db.knn_chunks(qv, k=80)):
            if c["similarity"] < ASK_MIN_SIM:
                break
            candidates[c["id"]] = c
            scores[c["id"]] = 1.0 / (RRF_K + rank)

    for rank, c in enumerate(db.search_chunks_fts(question, limit=80)):
        if scope_path and c["path"] != scope_path:
            continue
        candidates.setdefault(c["id"], dict(c, similarity=None))
        scores[c["id"]] = scores.get(c["id"], 0.0) + 1.0 / (RRF_K + rank)

    out, per = [], {}
    for cid in sorted(scores, key=scores.get, reverse=True):
        c = candidates[cid]
        if per.get(c["path"], 0) >= (k if scope_path else per_source):
            continue
        per[c["path"]] = per.get(c["path"], 0) + 1
        out.append(c)
        if len(out) >= k:
            break
    return out
