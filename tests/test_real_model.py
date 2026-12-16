"""Search quality with the real all-MiniLM-L6-v2 model.

Skipped unless the model is already downloaded (it runs offline). These are
the calibration checks the thresholds in brain/search.py were tuned on.
"""
import os

import pytest

NOTES = [
    ("Born energy", "Electrochemistry", "<p>The <strong>Born energy</strong> is the free energy change when an ion of radius a is moved from vacuum into a dielectric medium. It is larger for small ions.</p><p>Water, with its high permittivity, strongly stabilises ions.</p>"),
    ("Debye length", "Electrochemistry", "<p>The <strong>Debye length</strong> is the distance over which mobile ions screen an electric potential. It decreases as ionic strength increases, so adding salt shortens the range of electrostatic interactions.</p>"),
    ("Hydration shells", "Electrochemistry", "<p>Small cations such as Li+ and Mg2+ hold a tightly bound shell of water molecules.</p>"),
    ("Anisotropy", "Mechanics", "<p>An anisotropic material has properties that depend on direction. Wood and carbon-fibre composites are much stiffer along the fibres.</p>"),
    ("Fatigue failure", "Mechanics", "<p>Repeated cyclic loading below the yield strength can still break a part as cracks grow every cycle.</p>"),
    ("Transfection", "Biology", "<p>Transfection introduces foreign nucleic acids into eukaryotic cells.</p>"),
    ("REST APIs", "Programming", "<p>A REST API exposes resources over HTTP and replies with JSON.</p>"),
    ("Gibbs free energy", "Thermodynamics", "<p>A process at constant temperature and pressure is spontaneous when the change in Gibbs free energy is negative.</p>"),
    ("Lecture 7", "", "<h2>Electrolytes</h2><p>Screening by mobile ions: potentials decay faster at high salt.</p><h2>Admin</h2><p>Midterm is on Thursday in the main lecture hall.</p>"),
]
QUERIES = [
    ("how does adding salt affect electrostatic range", "Debye length"),
    ("material stiffer in one direction", "Anisotropy"),
    ("getting genetic material into cells", "Transfection"),
    ("when is a reaction spontaneous", "Gibbs free energy"),
    ("cracks growing under repeated loads", "Fatigue failure"),
    ("when is the midterm", "Lecture 7"),
]


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache("sentence-transformers/all-MiniLM-L6-v2", "model.safetensors"), str)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _model_cached(), reason="all-MiniLM-L6-v2 not downloaded")


@pytest.fixture()
def real_vault(tmp_path, monkeypatch):
    (tmp_path / "notes").mkdir()
    monkeypatch.setenv("BRAIN_DATA_DIR", str(tmp_path))
    from brain import db, indexer, storage
    monkeypatch.setattr(storage, "NOTES_DIR", tmp_path / "notes")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "brain.db")
    db.init_db()
    ids = {t: str(storage.create_note(t, h, [], folder=f or None)) for t, f, h in NOTES}
    indexer.sync_all()
    return ids


def test_search_by_meaning_ranks_the_right_note_first(real_vault):
    from brain import search
    for query, want in QUERIES:
        results = search.hybrid_search(query, limit=3)
        assert results and results[0]["title"] == want, (query, [r["title"] for r in results])
    assert search.hybrid_search("purple elephant banjo") == []


def test_unrelated_notes_are_not_related(real_vault):
    from brain import db
    related = {t for _p, t, _s in db.find_related(real_vault["Born energy"], top_k=8)}
    assert "Hydration shells" in related and "REST APIs" not in related and "Transfection" not in related
