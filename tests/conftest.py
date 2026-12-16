"""Shared fixtures: an isolated data folder and a fast, deterministic embedder.

The fake embedder hashes words into a 384-dimension bag-of-words vector, so
texts that share words are similar and unrelated texts are not — enough to
test ranking logic without downloading the real model. (Search quality with
the real model is covered by test_real_model.py when the model is cached.)
"""
import hashlib
import math
import re

import pytest

DIM = 384


def fake_embed(text: str) -> list[float]:
    v = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(word) < 3:
            continue
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
        v[(h >> 12) % DIM] += 0.5
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v] if any(v) else [1.0 / math.sqrt(DIM)] * DIM


class EmbedCounter:
    def __init__(self):
        self.calls = 0

    def batch(self, texts, *a, **k):
        self.calls += len(texts)
        return [fake_embed(t) for t in texts]

    def one(self, text):
        self.calls += 1
        return fake_embed(text)


@pytest.fixture()
def brain_env(tmp_path, monkeypatch):
    """Point every module at a fresh data folder and the fake embedder."""
    (tmp_path / "data" / "notes").mkdir(parents=True)
    monkeypatch.setenv("BRAIN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from brain import db, embeddings, indexer, search, storage
    monkeypatch.setattr(storage, "NOTES_DIR", tmp_path / "data" / "notes")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "data" / "brain.db")
    counter = EmbedCounter()
    for mod in (embeddings, indexer):
        monkeypatch.setattr(mod, "embed", counter.one)
        monkeypatch.setattr(mod, "embed_batch", counter.batch)
    monkeypatch.setattr(search, "embed", counter.one)
    db.init_db()
    return {"data": tmp_path / "data", "embed": counter}


def make_pdf(path, pages, title="", author="", header="Journal of Tests — Review", meta_title=""):
    """A PDF with a running header and page numbers on every page."""
    import pymupdf
    doc = pymupdf.open()
    for i, body in enumerate(pages, 1):
        page = doc.new_page()
        page.insert_text((72, 40), header, fontsize=8)
        y = 90
        if i == 1 and title:
            page.insert_textbox(pymupdf.Rect(72, 60, 540, 120), title, fontsize=20)
            y = 150
        page.insert_textbox(pymupdf.Rect(72, y, 540, 760), body, fontsize=11)
        page.insert_text((300, 800), str(i), fontsize=9)
    doc.set_metadata({"title": meta_title, "author": author})
    doc.save(str(path))
    return path
