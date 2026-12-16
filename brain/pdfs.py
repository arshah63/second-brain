"""PDF import and text extraction (PyMuPDF, local, no network).

Each imported PDF becomes:
- the original file, kept in ~/second-brain-data/files/
- a regular note (frontmatter `type: pdf`) that holds its metadata and your
  own notes/highlights about it — so it lives in folders, search, the graph
  and related-notes like any other note.

The extracted page text is derived data: the indexer re-extracts it whenever
the file changes, so nothing here needs to be stored twice.
"""
import hashlib
import logging
import re
import shutil
from collections import Counter
from pathlib import Path

from brain import storage

log = logging.getLogger(__name__)

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
_JUNK_TITLE_RE = re.compile(r"^(microsoft word|untitled|document\d*|\S+\.(docx?|pdf|tex|indd))", re.I)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)

MAX_PDF_MB = 300


def _pymupdf():
    import pymupdf  # imported lazily so the rest of the app works without it
    return pymupdf


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(1024).lstrip().startswith(b"%PDF")
    except OSError:
        return False


def _ocr_available() -> bool:
    return shutil.which("tesseract") is not None


def _block_lines(page) -> list[str]:
    """Paragraph blocks for one page, in reading order. Hyphenated line
    breaks ("deforma-\\ntion") are rejoined and lines inside a block are
    joined with spaces, so sentences survive intact."""
    out = []
    for block in page.get_text("blocks", sort=True):
        if len(block) >= 7 and block[6] != 0:  # image block
            continue
        text = block[4]
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        text = re.sub(r"\s*\n\s*", " ", text).strip()
        if text:
            out.append(text)
    return out


def extract_pages(path: Path, ocr: bool = True) -> tuple[list[str], int]:
    """Text of every page (blocks separated by blank lines).

    Returns (pages, ocr_pages). Scanned pages with no text layer are OCR'd
    when Tesseract is installed; otherwise they come back empty.
    Lines repeated on most pages (running headers/footers) and bare page
    numbers are dropped so they don't pollute search and embeddings.
    """
    pymupdf = _pymupdf()
    ocr_pages = 0
    page_blocks: list[list[str]] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            blocks = _block_lines(page)
            if ocr and sum(len(b) for b in blocks) < 25 and _ocr_available():
                try:
                    tp = page.get_textpage_ocr(dpi=200, full=True)
                    text = page.get_text("text", textpage=tp)
                    blocks = [b for b in (re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)) if b]
                    if blocks:
                        ocr_pages += 1
                except Exception as e:  # OCR is best-effort
                    log.warning("OCR failed on %s page %s: %s", path, page.number + 1, e)
            page_blocks.append(blocks)

    n = len(page_blocks)
    if n >= 4:
        counts = Counter(b for blocks in page_blocks for b in set(blocks) if len(b) < 120)
        repeated = {b for b, c in counts.items() if c >= max(3, n * 0.5)}
    else:
        repeated = set()
    pages = []
    for blocks in page_blocks:
        kept = [b for b in blocks if b not in repeated and not _PAGE_NUMBER_RE.match(b)]
        pages.append("\n\n".join(kept))
    return pages, ocr_pages


def _largest_text_on_first_page(doc) -> str:
    """Best guess at a paper's title: the biggest text near the top of page 1."""
    if not len(doc):
        return ""
    best_size, best = 0.0, []
    for block in doc[0].get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                size = span.get("size", 0)
                if len(text) < 3 or span.get("bbox", [0, 0, 0, 9999])[1] > doc[0].rect.height * 0.5:
                    continue
                if size > best_size + 0.5:
                    best_size, best = size, [text]
                elif abs(size - best_size) <= 0.5:
                    best.append(text)
    title = re.sub(r"\s+", " ", " ".join(best)).strip()
    return title if 5 <= len(title) <= 250 else ""


def read_metadata(path: Path) -> dict:
    """{title, authors, doi, pages} from the PDF's metadata and first pages."""
    pymupdf = _pymupdf()
    with pymupdf.open(str(path)) as doc:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip()
        if not title or _JUNK_TITLE_RE.match(title) or len(title) < 4:
            title = _largest_text_on_first_page(doc)
        authors = (meta.get("author") or "").strip()
        doi = ""
        for i in range(min(2, len(doc))):
            m = _DOI_RE.search(doc[i].get_text())
            if m:
                doi = m.group(1).rstrip(".,;)]}")
                break
        return {"title": title, "authors": authors, "doi": doi, "pages": len(doc)}


def _stored_name(original_name: str) -> str:
    stem = Path(original_name).stem
    safe = _SAFE_NAME_RE.sub("-", stem).strip(" .-")[:120] or "document"
    return storage.unique_path(storage.files_dir() / f"{safe}.pdf").name


def find_by_hash(sha1: str) -> Path | None:
    for note in storage.list_notes():
        try:
            if storage.read_note(note).get("pdf_sha1") == sha1:
                return note
        except Exception:
            continue
    return None


def import_pdf(src: Path, original_name: str | None = None, folder: str | None = None,
               tags: list[str] | None = None, move: bool = False) -> tuple[Path, bool]:
    """Copy a PDF into the vault and create its note.

    Returns (note_path, created). Importing the same file twice returns the
    existing note instead of making a duplicate.
    """
    src = Path(src)
    if not is_pdf(src):
        raise ValueError(f"{original_name or src.name} is not a PDF file")
    if src.stat().st_size > MAX_PDF_MB * 1024 * 1024:
        raise ValueError(f"{original_name or src.name} is larger than {MAX_PDF_MB} MB")
    sha1 = file_sha1(src)
    existing = find_by_hash(sha1)
    if existing:
        return existing, False
    try:
        meta = read_metadata(src)
    except Exception as e:
        raise ValueError(f"Could not open {original_name or src.name}: {e}") from e
    name = _stored_name(original_name or src.name)
    dest = storage.files_dir() / name
    if move:
        shutil.move(str(src), dest)
    else:
        shutil.copyfile(src, dest)
    title = meta["title"] or Path(original_name or src.name).stem.replace("_", " ").strip()
    extra = {
        "type": "pdf",
        "source_file": name,
        "original_name": original_name or src.name,
        "pdf_sha1": sha1,
        "pages": meta["pages"],
    }
    if meta["authors"]:
        extra["authors"] = meta["authors"]
    if meta["doi"]:
        extra["doi"] = meta["doi"]
    note = storage.create_note(title, "", tags or [], folder=folder, content_format="html", extra=extra)
    return note, True


def import_text_file(src: Path, original_name: str | None = None, folder: str | None = None) -> Path:
    """Import a .md or .txt file as an ordinary (Markdown) note."""
    raw = Path(src).read_text(encoding="utf-8", errors="replace")
    name = original_name or Path(src).name
    title = Path(name).stem.replace("_", " ").strip() or "Imported note"
    m = re.match(r"\s*#\s+(.+)", raw)
    if m:
        title = m.group(1).strip()[:200]
    return storage.create_note(title, raw, [], folder=folder, content_format="markdown")
