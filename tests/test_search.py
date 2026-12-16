from conftest import make_pdf


def _vault(storage, indexer):
    ids = {
        "debye": storage.create_note("Debye length", "<p>The <strong>Debye length</strong> is the distance over which mobile ions screen a potential. Adding salt shortens it.</p>", folder="Electrochemistry"),
        "born": storage.create_note("Born energy", "<p>Born energy of an ion entering a dielectric solvent like water.</p>", folder="Electrochemistry"),
        "rest": storage.create_note("REST APIs", "<p>HTTP endpoints return JSON documents to clients.</p>", folder="Programming"),
        "mixed": storage.create_note("Lecture 7", "<h2>Screening</h2><p>Mobile ions screen potentials; salt shortens the screening distance.</p><h2>Admin</h2><p>Midterm exam Thursday afternoon.</p>"),
    }
    indexer.sync_all()
    return {k: str(v) for k, v in ids.items()}


def test_hybrid_finds_by_meaning_and_by_keyword(brain_env):
    from brain import indexer, search, storage
    ids = _vault(storage, indexer)
    titles = [r["title"] for r in search.hybrid_search("salt shortens screening")]
    assert titles[0] in ("Debye length", "Lecture 7") and "REST APIs" not in titles
    kw = search.hybrid_search("JSON")
    assert kw[0]["title"] == "REST APIs" and kw[0]["match"] in ("keyword", "both")
    assert search.hybrid_search("zzzz qqqq") == []


def test_folder_filter(brain_env):
    from brain import indexer, search, storage
    _vault(storage, indexer)
    assert {r["folder"] for r in search.hybrid_search("ions", folder="Electrochemistry")} == {"Electrochemistry"}


def test_snippets_cannot_inject_html(brain_env):
    from brain import db, indexer, search, storage
    storage.create_note("Imported", "evil <img src=x onerror=alert(1)> payload text", content_format="markdown")
    indexer.sync_all()
    for snippet in [h["snippet"] for h in db.search_fts("payload")] + [r["snippet"] for r in search.hybrid_search("payload")]:
        assert "<img" not in snippet and "&lt;img" in snippet or "onerror" not in snippet


def test_explain_shows_the_matching_passages(brain_env):
    from brain import indexer, search, storage
    ids = _vault(storage, indexer)
    pairs = search.explain(ids["debye"], ids["mixed"])
    assert pairs and "Screening" in pairs[0]["b"] and "Midterm" not in pairs[0]["b"]


def test_related_uses_best_passage_and_folder_bonus(brain_env):
    import numpy as np
    from brain import db, indexer, storage
    ids = _vault(storage, indexer)
    related = {p: s for p, _t, s in db.find_related(ids["debye"], top_k=5, min_similarity=0.0)}
    assert ids["mixed"] in related                     # one matching section is enough
    # Same folder (Born energy and Debye length): shown score = raw best match + 0.20.
    shown = {p: s for p, _t, s in db.find_related(ids["born"], top_k=5, min_similarity=0.0)}[ids["debye"]]
    whole = float(np.dot(db.get_vector(ids["born"]), db.get_vector(ids["debye"])))
    raw = max(whole, db.passage_best(ids["born"]).get(ids["debye"], -1.0))
    assert abs(shown - min(1.0, raw + db.FOLDER_BONUS)) < 1e-4


def test_related_pdf_pages_and_retrieve_caps_per_source(brain_env, tmp_path):
    from brain import indexer, pdfs, search, storage
    ids = _vault(storage, indexer)
    pdf = make_pdf(tmp_path / "s.pdf", [
        "Mobile ions screen potentials; salt shortens the Debye length screening distance.",
        "Unrelated page about fluid pumps and turbines.",
        "More on Debye screening length and mobile ions with salt.",
    ], title="Screening Review")
    note, _ = pdfs.import_pdf(pdf, "s.pdf")
    indexer.sync_all()
    pages = search.related_pdf_passages(ids["debye"])
    assert pages and pages[0]["path"] == str(note) and pages[0]["page"] in (1, 3)
    got = search.retrieve("mobile ions salt screening", k=8, per_source=2)
    from collections import Counter
    assert max(Counter(c["path"] for c in got).values()) <= 2
    scoped = search.retrieve("screening", scope_path=str(note))
    assert scoped and {c["path"] for c in scoped} == {str(note)}
