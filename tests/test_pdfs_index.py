import shutil

import pytest

from conftest import make_pdf

PAGES = [
    "Abstract. Ions interact with dipoles in polar solvents. DOI: 10.1021/acs.test.2025.001.\n\n"
    "The Born model treats an ion as a charged sphere in a dielectric continuum.",
    "Debye screening: mobile ions screen electrostatic potentials; the Debye length shrinks with ionic strength.",
    "Hydration shells form around small multivalent cations such as magnesium.",
    "A surface force apparatus measures the stiffness of hydration layers.",
]


@pytest.fixture()
def sample_pdf(tmp_path):
    return make_pdf(tmp_path / "paper.pdf", PAGES, title="Ions in Polar Solvents", author="A. Researcher")


def test_metadata_and_cleaning(brain_env, sample_pdf):
    from brain import pdfs
    meta = pdfs.read_metadata(sample_pdf)
    assert meta["title"] == "Ions in Polar Solvents"     # from the biggest text, metadata title is empty
    assert meta["authors"] == "A. Researcher" and meta["pages"] == 4
    assert meta["doi"] == "10.1021/acs.test.2025.001"
    pages, ocr = pdfs.extract_pages(sample_pdf)
    assert not any("Journal of Tests" in p for p in pages)  # running header removed
    assert all(not p.strip().endswith(str(i)) for i, p in enumerate(pages, 1))  # page numbers removed
    assert "Debye length" in pages[1]


def test_import_once_and_index_pages(brain_env, sample_pdf):
    from brain import db, indexer, pdfs, storage
    note, created = pdfs.import_pdf(sample_pdf, "paper.pdf", folder="Papers")
    assert created and storage.file_path("paper.pdf").is_file()
    again, created2 = pdfs.import_pdf(sample_pdf, "copy.pdf")
    assert again == note and not created2
    indexer.sync_all()
    meta = db.get_file_meta(str(note))
    assert meta["kind"] == "pdf" and meta["folder"] == "Papers"
    pages = {c["page"] for c in db.chunks_for(str(note))}
    assert pages == {1, 2, 3, 4}
    hits = db.search_fts("ionic strength")
    assert hits and hits[0]["path"] == str(note)


def test_not_a_pdf_is_rejected(brain_env, tmp_path):
    from brain import pdfs
    fake = tmp_path / "evil.pdf"
    fake.write_text("<script>alert(1)</script>")
    with pytest.raises(ValueError):
        pdfs.import_pdf(fake, "evil.pdf")


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract not installed")
def test_scanned_page_is_read_with_ocr(brain_env, tmp_path):
    import pymupdf
    from brain import pdfs
    src = make_pdf(tmp_path / "src.pdf", ["Electrostatic screening by mobile ions in water"], header="")
    pix = pymupdf.open(str(src))[0].get_pixmap(dpi=200)
    scanned = pymupdf.open()
    page = scanned.new_page()
    page.insert_image(page.rect, pixmap=pix)          # image only, no text layer
    scanned.save(str(tmp_path / "scan.pdf"))
    pages, ocr_pages = pdfs.extract_pages(tmp_path / "scan.pdf")
    assert ocr_pages == 1 and "screening" in pages[0].lower()


def test_incremental_reindex_reuses_unchanged_passages(brain_env, sample_pdf):
    from brain import indexer, pdfs, storage
    note, _ = pdfs.import_pdf(sample_pdf, "paper.pdf")
    indexer.sync_all()
    counter = brain_env["embed"]
    before = counter.calls
    assert indexer.sync_all()["indexed"] == 0 and counter.calls == before  # nothing changed
    storage.update_note(note, content="<h3>Highlights</h3><blockquote>Born model</blockquote>")
    indexer.sync_all()
    assert counter.calls - before == 1  # only the new highlight passage was embedded


def test_trash_forever_deletes_the_stored_pdf(brain_env, sample_pdf):
    from brain import pdfs, storage
    note, _ = pdfs.import_pdf(sample_pdf, "paper.pdf")
    tid = storage.trash_note(note)
    assert storage.file_path("paper.pdf").is_file()   # still restorable
    storage.delete_trash_item(tid)
    assert not storage.file_path("paper.pdf").is_file()


def test_deleted_notes_leave_no_chunks(brain_env):
    from brain import db, indexer, storage
    p = storage.create_note("Temp", "<p>temporary words</p>")
    indexer.sync_all()
    assert db.has_chunks(str(p))
    p.unlink()
    indexer.sync_all()
    assert not db.has_chunks(str(p)) and not db.search_chunks_fts("temporary")
