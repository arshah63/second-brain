# Second Brain

A local-first personal knowledge base that connects your notes for you. Write a note and it shows you related notes you wrote weeks or months ago, matched by meaning rather than shared keywords or manual links.

Built for engineering and science notes: rich text, nested lists, checklists, subscripts, superscripts and LaTeX equations, all running on your own machine with no account, API key or cloud service.

## Features

- **Automatic semantic connections.** Every note is embedded locally with `all-MiniLM-L6-v2`. Opening or saving a note lists the most related notes, ranked by similarity.
- **Folders that count.** Notes filed in the same folder get a similarity bonus, so your own organization and the model's judgment work together.
- **Interactive knowledge graph.** Pan, zoom, drag notes into place (they stay where you drop them) and click any node to open it. Nodes are colored by folder, and edges require mutual top-5 similarity to keep the graph readable.
- **Rich-text editor.** Bold, italic, underline, colors, headings, nested bullet and numbered lists (Tab / Shift+Tab), checklists, rich paste, and Cmd/Ctrl+S to save.
- **Math.** Insert LaTeX with the ∑ button or type `$...$`, `$$...$$` or `\[...\]`. Equations are rendered locally to SVG.
- **Resurfacing.** `brain resurface` brings back older notes related to what you've written recently.
- **Fast saves.** Notes are written to disk immediately; embedding happens in a background worker.
- **No lock-in.** Notes are plain files with YAML frontmatter. The vector index is derived data and can be rebuilt anytime.

## Requirements

- Python 3.10 or newer
- About 100 MB of disk for the embedding model, downloaded once on first use

## Install

```bash
git clone https://github.com/arshah63/second-brain.git
cd second-brain
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

## Usage

### Web app

```bash
brain serve
```

Opens `http://127.0.0.1:5050` in your browser. From there you can create, edit, search and organize notes, and open the graph.

Options: `--port 8080` to change the port, `--no-browser` to skip opening a tab.

### Command line

```bash
brain add -t "Stiffness" --tags "mechanics" -c "Resistance to deformation under load."
brain list
brain show stiffness
brain edit stiffness -c "Added a line."            # appends; use --replace to overwrite
brain related stiffness --top 10
brain delete stiffness
brain resurface --days 7
brain reindex                                      # rebuild the search index from your notes
brain graph                                        # export a static graph.html
```

`show`, `edit`, `delete` and `related` accept part of a title or filename.

## Where your notes live

Notes are stored in `~/second-brain-data/notes/`, separate from the code, so updating or reinstalling the app never touches them. The search index lives at `~/second-brain-data/brain.db` and can be deleted and rebuilt with `brain reindex`.

To keep your data somewhere else, such as a synced folder:

```bash
export BRAIN_DATA_DIR="/path/to/folder"
```

## How it works

```
notes (files on disk)  ──►  MiniLM embeddings  ──►  SQLite + sqlite-vec
        │                                                │
        ▼                                                ▼
 rich-text editor                          related notes · graph · resurfacing
```

- **Storage:** one file per note with YAML frontmatter (title, created date, tags, format). New notes store sanitized HTML; older Markdown notes are still supported.
- **Similarity:** cosine similarity between normalized 384-dimension vectors, plus a 0.20 bonus for notes in the same folder.
- **Graph:** edges need a similarity of at least 0.55 and must be in each note's top 5 in both directions.
- **Security:** saved HTML is sanitized with Bleach, and folder paths are checked so they can't escape the notes directory. The server listens on localhost only.

## Tech stack

Python, Flask, Click, sentence-transformers, SQLite with sqlite-vec, Bleach, Matplotlib (equation rendering) and D3 (graph). Front-end libraries are bundled in `brain/static/`, so the app works offline.

## Known limitations

- Deleting a note in the web app is immediate and permanent; there is no trash yet.
- "Recent" for resurfacing is based on file modification time.
- There are no `[[wiki-links]]` or backlinks yet; connections are semantic plus folder-based.
- The note list reads every note on each page load, which slows down with very large vaults.
- There is no automated test suite yet.
