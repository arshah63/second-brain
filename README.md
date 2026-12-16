# Second Brain

A local-first personal knowledge base that connects your notes for you. Write a note and it shows you related notes you wrote weeks or months ago, matched by meaning rather than shared keywords, alongside the links you make yourself with `[[wiki-links]]`.

Built for engineering and science notes: rich text, tables, nested lists, checklists, subscripts, superscripts and LaTeX equations, all running on your own machine with no account, API key or cloud service.

## Features

- **Automatic semantic connections.** Every note is embedded locally with `all-MiniLM-L6-v2`. Opening or saving a note lists the most related notes, ranked by similarity.
- **`[[Wiki-links]]` and backlinks.** Type `[[Note Title]]` or `[[Note Title|alias]]`. Links render as clickable pills, every note shows what links to it, and links to notes that don't exist yet resolve once you create them.
- **Folders that count.** Notes in the same folder get a similarity bonus, so your own organization and the model's judgment work together.
- **Interactive knowledge graph.** Pan, zoom, drag notes into place (they stay where you drop them) and click a node to open it. Nodes are colored by folder; a focus mode shows the neighborhood around one note, so large vaults stay readable.
- **Full-text search** with highlighted snippets, powered by SQLite FTS5.
- **Rich-text editor.** Bold, italic, underline, colors, headings, nested bullet and numbered lists (Tab / Shift+Tab), checklists, tables with cell colors, rich paste, and Cmd/Ctrl+S to save.
- **Math.** Insert LaTeX with the ∑ button or type `$...$`, `$$...$$` or `\[...\]`. Equations render instantly and are stored as editable LaTeX.
- **Trash with restore.** Deleting moves a note to the trash; restore it or delete it forever from the Trash page.
- **Resurfacing.** `brain resurface` brings back older notes related to what you've written recently.
- **Fast at any size.** Saves return immediately while embedding runs in the background, only changed notes are re-embedded, and the note list is paginated from a metadata cache.
- **No lock-in.** Notes are plain files with YAML frontmatter. The database is derived data and can be rebuilt anytime.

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

Opens `http://127.0.0.1:5050` in your browser. Options: `--port 8080` to change the port, `--no-browser` to skip opening a tab.

### Command line

```bash
brain add -t "Title" -c "Body with [[Other Note]]" --tags "a, b" [-f folder]
brain list [--page 2] [--limit 25] [--folder work]
brain show <query>             # find by title (exact, then partial match)
brain edit <query> [--title T] [--tags "a,b"] [-c "text"] [--append/--replace]
brain delete <query> [--yes] [--permanent]
brain trash                    # list trashed notes
brain restore <query>          # restore from trash
brain empty-trash [--yes]
brain search <query>           # full-text search
brain related <query>          # semantically similar notes
brain links <query>            # outgoing links and backlinks
brain reindex [--full]         # index new/changed notes; --full rebuilds everything
brain resurface [--days 7]     # older notes related to recent ones
brain graph                    # export a static graph.html
```

## Where your notes live

Notes are stored in `~/second-brain-data/notes/`, separate from the code, so updating or reinstalling the app never touches them. Deleted notes go to `~/second-brain-data/.trash/` until you empty it. The database (`brain.db`) holds only derived data; if it's deleted, `brain reindex --full` rebuilds it.

To keep your data somewhere else, such as a synced folder:

```bash
export BRAIN_DATA_DIR="/path/to/folder"
```

## How it works

| Layer | Technology | Why |
|---|---|---|
| Notes | Files with YAML frontmatter | Portable, readable without the app |
| Metadata (title, tags, dates, folder) | SQLite table | List pages never scan the filesystem |
| Keyword search | SQLite FTS5 | Fast, no extra services |
| Semantic search | sqlite-vec nearest-neighbor search | Similarity search runs inside SQLite |
| Embeddings | `all-MiniLM-L6-v2` (384 dimensions, local) | No network or API keys after the first download |

- **Similarity:** cosine similarity between normalized vectors, plus a 0.20 bonus for notes in the same folder.
- **Graph:** an edge needs a similarity of at least 0.55 and must be in each note's top 5 in both directions, which keeps weak matches out.
- **Security:** saved HTML is sanitized with Bleach, folder paths are checked so they can't escape the notes directory, destructive actions use POST requests, and the server listens on localhost only.

## Tech stack

Python, Flask, Click, sentence-transformers, SQLite (FTS5 and sqlite-vec), Bleach, Matplotlib (equation rendering) and D3 (graph). Front-end libraries are bundled in `brain/static/`, so the app works offline.

## Known limitations

- Equations are rendered with Matplotlib's math engine, which supports most but not all LaTeX.
- An equation can't be edited after it's inserted; delete it and insert it again.
- Folder names are normalized to lowercase.
- There is no automated test suite yet.
