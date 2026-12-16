# Second Brain

A local-first personal knowledge base that connects your notes for you. Write a note or import a PDF, and it shows you related notes, the specific PDF pages that relate, and *why* they're connected. Ask questions in plain English and get answers written from your own notes, with citations down to the page.

Built for engineering and science coursework: rich text, tables, LaTeX equations, PDFs of papers and lecture slides, and flashcards with spaced repetition. Everything runs on your own machine; an AI model is optional.

## Features

**Find and connect**
- **Search by meaning and by words.** Keyword search (SQLite FTS5) and meaning search (local embeddings) are merged, so "how does salt affect electrostatic range" finds your Debye-length note even though it never says "salt". Results show which PDF page matched and whether a result matched by meaning.
- **Related notes, explained.** Every note lists related notes; click **Why?** to see the two passages that match. Notes are compared paragraph by paragraph, so a lecture note covering three topics still connects to each of them.
- **`[[Wiki-links]]` and backlinks**, plus a similarity bonus for notes in the same folder.
- **Interactive knowledge graph.** Pan, zoom, drag notes into place, click to open. PDFs appear as single outlined nodes.
- **⌘K / Ctrl+K command bar** to jump to any note, search, ask, or open any page.

**PDFs and documents**
- **Import PDFs, Markdown and text files** from the Import page, by dropping files on any page, or with `brain import`.
- Text is extracted page by page (PyMuPDF), running headers/footers and page numbers are removed, and title, authors and DOI are detected. Scanned pages are read with OCR when Tesseract is installed.
- **Built-in viewer** with selectable text. Select a passage to **save a highlight** (with its page number) to the PDF's notes, **start a new note** quoting it, or **ask about it**.
- Notes show **related pages in your PDFs**; search results open the PDF at the matching page.

**Ask your notes**
- Answers are written only from your notes and PDFs, with numbered citations that link to the exact note or page. Scope a question to one PDF with **Ask this PDF**.
- Choose the model in Settings: **Claude** (Anthropic API, best answers), **Ollama** (runs on your computer, fully private), or **off** (shows the best-matching passages without a written answer).

**Write**
- Rich-text editor: headings, nested lists (Tab / Shift+Tab), checklists, tables with cell colours, text colours, sub/superscript, rich paste.
- **Equations**: insert with ∑ (or type `$…$`, `$$…$$`, `\[…\]`) with a live preview; **click any equation to edit it**.
- **Autosave** a moment after you stop typing, and **version history**: a version is kept every time you save (and every 10 minutes while autosaving); preview and restore any of the last 50.
- Folders keep the names you type ("NANO 247", "Thermodynamics").

**Study**
- **Flashcards from your notes.** Second Brain suggests cards from definitions ("Entropy measures…"), **bold** terms (fill in the blank) and equations; you choose which to keep and can edit them. With an AI model set up, it can suggest more.
- **Spaced repetition** (SM-2): cards you know come back after longer gaps, cards you miss come back the same day. Review with the keyboard (space to reveal, 1–4 to grade).

## Requirements

- Python 3.10 or newer
- About 100 MB of disk for the embedding model (downloaded once on first use, then used offline)
- Optional: [Tesseract](https://github.com/tesseract-ocr/tesseract) for scanned PDFs (`brew install tesseract`), [Ollama](https://ollama.com) for a private local AI model, or a Claude API key

## Install

```bash
git clone https://github.com/arshah63/second-brain.git
cd second-brain
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

## Use it

### Open it like an app (macOS)

```bash
brain install-app
```

This adds **Second Brain** to your Applications folder and starts the server in the background whenever you log in, so you never need Terminal again. Open it from Spotlight or drag it to the Dock. It opens in its own window when Chrome, Edge or Brave is installed, otherwise in your default browser. `brain uninstall-app` removes both; your notes are never touched.

### Or run the server yourself

```bash
brain serve            # opens http://127.0.0.1:5050
```

Options: `--port 8080`, `--no-browser`.

### Command line

```bash
brain add -t "Title" -c "Body with [[Other Note]]" --tags "a, b" [-f folder]
brain import paper.pdf slides.pdf notes.md [-f "NANO 247"]
brain search <query> [--keyword]     # by meaning and words; --keyword for exact words only
brain ask "Why do small ions have larger solvation energies?"
brain list [--page 2] [--folder work]
brain show <query>
brain edit <query> [--title T] [--tags "a,b"] [-c "text"] [--append/--replace]
brain related <query>                # semantically related notes
brain links <query>                  # outgoing links and backlinks
brain delete <query> [--permanent]   # moves to trash unless --permanent
brain trash | brain restore <query> | brain empty-trash
brain study                          # cards due today
brain resurface [--days 7]           # older notes related to recent ones
brain reindex [--full]
brain graph                          # export a static graph.html
brain install-app | brain uninstall-app
```

## Setting up "Ask"

Open **Settings** (gear icon):
- **Claude:** paste an API key from console.anthropic.com (or set `ANTHROPIC_API_KEY`). The question and the retrieved passages are sent to Anthropic; nothing else is.
- **Ollama:** install it, run `ollama pull llama3.1:8b`, and choose Ollama. Nothing leaves your computer. Needs roughly 8 GB of free memory.
- **Automatic** (default) uses Claude if a key is set, otherwise Ollama if it's running, otherwise shows passages only.

## Where your data lives

Everything is in `~/second-brain-data/` (override with `BRAIN_DATA_DIR`):

| Path | What | Safe to delete? |
|---|---|---|
| `notes/` | Your notes: files with YAML frontmatter, readable without the app | No |
| `files/` | Original imported PDFs | No |
| `study.db` | Flashcards and review history | No |
| `.history/` | Earlier versions of notes | Only if you don't need them |
| `.trash/` | Deleted notes until you empty the trash | — |
| `settings.json` | Settings, including an API key if you saved one (owner-only permissions) | Yes |
| `brain.db` | Search index and embeddings | Yes: `brain reindex --full` rebuilds it |

## How it works

```
notes + PDFs ──► passages (paragraph-sized, headings start a new one)
                    │
                    ├──► embeddings (all-MiniLM-L6-v2, local) ──► sqlite-vec nearest-neighbour index
                    └──► SQLite FTS5 keyword index
                                     │
        related notes · "why?" · search by meaning · related PDF pages · Ask (retrieval) · graph
```

- **Passages:** notes and PDF pages are split into ~600-character passages; a passage never spans two PDF pages, so every citation has a page number. Re-indexing only embeds passages that changed.
- **Related notes:** the better of whole-note similarity and the best single passage match, plus 0.20 for the same folder and 0.35 for a `[[link]]`. Thresholds were calibrated with the real model: unrelated passages score below ~0.1, related ones 0.35–0.6.
- **Search:** keyword and meaning results combined with reciprocal rank fusion.
- **Ask:** the 8 best passages (at most 3 per source) are sent to the model with instructions to answer only from them and cite each claim.
- **Security:** all displayed HTML (notes, imported files, PDF text, AI answers) goes through one allow-list sanitizer. The server only answers on localhost, rejects requests from other websites (CSRF) and other host names (DNS rebinding), and stored files can't be read outside their folder.

## Tech stack

Python, Flask, Click, sentence-transformers, SQLite (FTS5 + sqlite-vec), PyMuPDF, NumPy, Bleach, Matplotlib (equations), D3 (graph), pdf.js (viewer). Front-end libraries are bundled in `brain/static/`, so the app works offline.

## Tests

```bash
pip install -e ".[test]"
pytest
```

41 tests cover chunking, storage and history, PDF extraction (including OCR), incremental indexing, search, Ask (against stand-in Claude and Ollama servers), flashcards and scheduling, the macOS launcher, every web route and CLI command, and the request guard. `tests/test_real_model.py` checks search quality with the real model and runs when it's downloaded.

## Known limitations

- Equations are rendered with Matplotlib's math engine, which supports most but not all LaTeX.
- Equations inside PDFs are extracted as plain text, which is fine for search but loses their layout.
- Flashcard suggestions without an AI model only find definitions, bold terms and equations.
- `install-app` is macOS-only; on Windows and Linux, run `brain serve`.
