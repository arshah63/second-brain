from pathlib import Path

import click

from brain import db, indexer, storage


@click.group()
def cli():
    """Second Brain — a self-connecting personal knowledge base."""
    db.init_db()


def _print_related(path) -> None:
    related = db.find_related(str(path), top_k=5)
    if not related:
        return
    click.echo("\nRelated notes:")
    for rel_path, rel_title, similarity in related:
        click.echo(f"  • {rel_title}  ({rel_path})  [{similarity:.0%} related]")


@cli.command()
@click.option("--title", "-t", required=True, help="Note title.")
@click.option("--tags", default="", help="Comma-separated tags.")
@click.option("--folder", "-f", default=None, help="Folder to file the note in.")
@click.option("--content", "-c", default=None, help="Note content (skip to open editor).")
def add(title, tags, folder, content):
    """Add a new note."""
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]

    if content is None:
        click.echo("Enter note content. Finish with a line containing only 'EOF':")
        lines = []
        while True:
            line = input()
            if line.strip() == "EOF":
                break
            lines.append(line)
        content = "\n".join(lines)

    path = storage.create_note(title, content, tag_list, folder=folder, content_format="markdown")
    click.echo(f"✓ Saved note: {path}")

    indexer.index_note_file(path)
    _print_related(path)


@cli.command(name="list")
@click.option("--limit", default=25, help="Notes per page.")
@click.option("--page", default=1, help="Page number (1-based).")
@click.option("--folder", default=None, help="Only notes in this folder.")
def list_notes_cmd(limit, page, folder):
    """List notes (newest first, paginated)."""
    # Make sure the metadata cache is warm so listing never scans files.
    indexer.sync_all()
    page = max(1, page)
    total = db.count_files(folder)
    notes = db.list_files(folder=folder, limit=limit, offset=(page - 1) * limit)
    if not notes:
        if total == 0:
            click.echo("No notes yet. Add one with `brain add -t \"Title\"`.")
        else:
            click.echo(f"No notes on page {page}.")
        return
    for n in notes:
        tag_str = f" [{', '.join(n['tags'])}]" if n["tags"] else ""
        folder_str = f" 📁{n['folder']}" if n["folder"] else ""
        click.echo(f"{n['updated'] or n['created']}  {n['title']}{tag_str}{folder_str}")
    pages = max(1, (total + limit - 1) // limit)
    if pages > 1:
        click.echo(f"\nPage {page}/{pages} ({total} notes) — use --page N")


@cli.command()
@click.argument("query")
def show(query):
    """Show a note's content."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return
    post = storage.read_note(path)
    click.echo(f"# {post.get('title')}")
    click.echo(f"Created: {post.get('created')}  Updated: {post.get('updated', '?')}  Tags: {', '.join(post.get('tags', []))}")
    click.echo("-" * 40)
    click.echo(post.content)
    _print_related(path)


@cli.command()
@click.argument("query")
@click.option("--content", "-c", default=None, help="New content to append or replace (omit to keep).")
@click.option("--append/--replace", default=True, help="Append to or replace note content.")
@click.option("--title", default=None, help="Rename the note.")
@click.option("--tags", default=None, help="Replace tags (comma-separated).")
def edit(query, content, append, title, tags):
    """Edit an existing note."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return
    if content is None and title is None and tags is None:
        click.echo("Nothing to change. Pass --content, --title, or --tags.")
        return
    post = storage.read_note(path)
    if content is None:
        new_content = post.content
    elif append:
        new_content = post.content + "\n\n" + content
    else:
        new_content = content
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags is not None else None
    storage.update_note(
        path,
        title=title,
        tags=tag_list,
        content=new_content,
        content_format=post.get("content_format", "markdown"),
    )
    click.echo(f"✓ Updated: {path}")

    indexer.index_note_file(path)
    _print_related(path)


@cli.command()
@click.argument("query")
@click.option("--yes", is_flag=True, help="Skip confirmation prompt.")
@click.option("--permanent", is_flag=True, help="Delete permanently instead of moving to trash.")
def delete(query, yes, permanent):
    """Delete a note (moves to trash by default; restore with `brain restore`)."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return
    post = storage.read_note(path)
    if not yes:
        confirm = input(f"Delete '{post.get('title')}' ({path.name})? [y/N]: ")
        if confirm.strip().lower() != "y":
            click.echo("Cancelled.")
            return
    if permanent:
        path.unlink()
        click.echo(f"✓ Permanently deleted: {path}")
    else:
        trash_id = storage.trash_note(path)
        click.echo(f"✓ Moved to trash: {post.get('title')}  (restore with `brain restore \"{post.get('title')}\"`)")
    db.delete_note(str(path))


@cli.command(name="trash")
def trash_list_cmd():
    """List trashed notes."""
    items = storage.list_trash()
    if not items:
        click.echo("Trash is empty.")
        return
    for item in items:
        click.echo(f"{item['trashed_at']}  {item['title']}  [id: {item['trash_id']}]")


@cli.command()
@click.argument("query")
def restore(query):
    """Restore a trashed note (match by title or trash id)."""
    items = storage.list_trash()
    ql = query.strip().lower()
    match = next((i for i in items if i["trash_id"] == query.strip()), None)
    if not match:
        match = next((i for i in items if i["title"].lower() == ql), None)
    if not match:
        match = next((i for i in items if ql in i["title"].lower()), None)
    if not match:
        click.echo(f"Nothing in trash matching '{query}'.")
        return
    dest = storage.restore_note(match["trash_id"])
    if not dest:
        click.echo("Could not restore that note.")
        return
    indexer.index_note_file(dest)
    click.echo(f"✓ Restored: {dest}")


@cli.command(name="empty-trash")
@click.option("--yes", is_flag=True, help="Skip confirmation prompt.")
def empty_trash_cmd(yes):
    """Permanently delete everything in the trash."""
    if not yes:
        confirm = input("Permanently delete everything in the trash? [y/N]: ")
        if confirm.strip().lower() != "y":
            click.echo("Cancelled.")
            return
    n = storage.empty_trash()
    click.echo(f"✓ Emptied trash ({n} note{'s' if n != 1 else ''}).")


@cli.command()
@click.argument("query")
@click.option("--limit", default=10, help="Max results.")
@click.option("--keyword", is_flag=True, help="Exact words only (skip matching by meaning).")
def search(query, limit, keyword):
    """Search notes and PDFs by words and by meaning."""
    from brain import search as search_mod
    indexer.sync_all()
    if keyword:
        results = [{"title": r["title"], "path": r["path"], "page": None, "match": "keyword"}
                   for r in db.search_fts(query, limit=limit)]
    else:
        results = search_mod.hybrid_search(query, limit=limit)
    if not results:
        click.echo(f"No notes match '{query}'.")
        return
    for r in results:
        where = f", p. {r['page']}" if r.get("page") else ""
        how = "  (by meaning)" if r.get("match") == "meaning" else ""
        click.echo(f"• {r['title']}{where}{how}  ({r['path']})")


@cli.command(name="links")
@click.argument("query")
def links_cmd(query):
    """Show a note's outgoing [[wiki-links]] and backlinks."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return
    key = str(path)
    outgoing = db.get_outgoing_links(key)
    backlinks = db.get_backlinks(key)
    post = storage.read_note(path)
    click.echo(f"Links for '{post.get('title')}':")
    if outgoing:
        click.echo("  Links to:")
        for _p, t in outgoing:
            click.echo(f"    • {t}")
    if backlinks:
        click.echo("  Linked from:")
        for _p, t in backlinks:
            click.echo(f"    • {t}")
    if not outgoing and not backlinks:
        click.echo("  (no links yet — add [[Note Title]] in the note body)")


@cli.command()
@click.argument("query")
@click.option("--top", default=5, help="Number of related notes to show.")
@click.option("--min-similarity", default=0.35, help="Hide matches below this similarity (0-1).")
def related(query, top, min_similarity):
    """Show notes semantically related to a given note."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return

    results = db.find_related(str(path), top_k=top, min_similarity=min_similarity)
    if not results:
        click.echo("No sufficiently related notes found (or this note isn't indexed yet — try `brain reindex`).")
        return

    post = storage.read_note(path)
    click.echo(f"Notes related to '{post.get('title')}':")
    for rel_path, rel_title, similarity in results:
        click.echo(f"  • {rel_title}  ({rel_path})  [{similarity:.0%} related]")


@cli.command()
@click.option("--full", is_flag=True, help="Re-embed every note from scratch.")
def reindex(full):
    """Index new/changed notes (incremental by default)."""
    notes = storage.list_notes()
    if not notes:
        click.echo("No notes to index.")
        return
    stats = indexer.sync_all(full=full)
    click.echo(
        f"✓ Indexed {stats['indexed']} note{'s' if stats['indexed'] != 1 else ''} "
        f"({stats['skipped']} unchanged skipped, {stats['pruned']} removed)."
    )


@cli.command()
@click.option("--days", default=7, help="Look at notes touched within this many days.")
@click.option("--top", default=3, help="Max old notes resurfaced per recent note.")
@click.option("--min-similarity", default=0.35, help="Hide matches below this similarity (0-1).")
def resurface_cmd(days, top, min_similarity):
    """Resurface old notes related to what you've added/edited recently."""
    from brain import resurface as resurface_mod

    results = resurface_mod.resurface(days=days, top_k=top, min_similarity=min_similarity)

    if not results:
        click.echo(f"Nothing to resurface — no strong connections found from the last {days} day(s) of activity.")
        return

    click.echo(f"Old notes worth revisiting, based on the last {days} day(s):\n")
    for old_path, triggers in results.items():
        post = storage.read_note(old_path)
        title = post.get("title", Path(old_path).stem)
        click.echo(f"• {title}  ({old_path})")
        for recent_path, recent_title, similarity in triggers:
            click.echo(f"    ↳ related to '{recent_title}'  [{similarity:.0%} related]")
        click.echo()


cli.add_command(resurface_cmd, name="resurface")


@cli.command()
@click.option("--min-similarity", default=0.35, help="Minimum similarity to draw a connection.")
def graph(min_similarity):
    """Generate a visual graph of notes and their connections (graph.html)."""
    from brain.graph import generate_graph

    notes = storage.list_notes()
    if len(notes) < 2:
        click.echo("Need at least 2 notes to build a graph.")
        return

    indexer.sync_all()
    path = generate_graph(min_similarity=min_similarity)
    click.echo(f"✓ Graph written to {path.resolve()}")
    click.echo("Open it in your browser to view it.")


@cli.command()
@click.option("--port", default=5050, help="Port to run the web UI on.")
@click.option("--no-browser", is_flag=True, help="Don't auto-open a browser tab.")
def serve(port, no_browser):
    """Launch the web UI for adding/editing/browsing notes."""
    from brain.web import run

    click.echo(f"Starting Second Brain web UI at http://127.0.0.1:{port}")
    click.echo("Press Ctrl+C to stop.")
    run(port=port, open_browser=not no_browser)


@cli.command(name="import")
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--folder", "-f", default=None, help="Folder to file the imports in.")
@click.option("--tags", default="", help="Comma-separated tags (PDFs).")
def import_cmd(files, folder, tags):
    """Import PDFs, Markdown or text files as notes."""
    from brain import pdfs
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    for f in files:
        try:
            if f.suffix.lower() == ".pdf":
                note, is_new = pdfs.import_pdf(f, f.name, folder=folder, tags=tag_list)
                if not is_new:
                    click.echo(f"• {f.name}: already imported ({note})")
                    continue
            elif f.suffix.lower() in (".md", ".markdown", ".txt"):
                note = pdfs.import_text_file(f, f.name, folder=folder)
            else:
                click.echo(f"✗ {f.name}: only PDF, Markdown and text files can be imported")
                continue
        except ValueError as e:
            click.echo(f"✗ {e}")
            continue
        click.echo(f"✓ {f.name} → {note}")
        indexer.index_note_file(note)
        meta = db.get_file_meta(str(note)) or {}
        click.echo(f"  indexed {db.chunk_count(str(note))} passages" + (f" ({meta.get('title')})" if meta else ""))


@cli.command()
@click.argument("question", nargs=-1, required=True)
def ask(question):
    """Ask a question; the answer is written from your notes, with sources."""
    from brain import ask as ask_mod
    indexer.sync_all()
    q = " ".join(question)
    result = ask_mod.ask(q)
    if result["answer"]:
        click.echo(result["answer"] + "\n")
    elif result["error"]:
        click.echo(f"(The model couldn't answer: {result['error']})\n")
    elif result["sources"]:
        click.echo("(No AI model is set up — showing the most relevant passages. See Settings in the web app.)\n")
    else:
        click.echo("Nothing in your notes matches that question.")
    for s in result["sources"]:
        snippet = " ".join(s["text"].split())[:160]
        click.echo(f"[{s['n']}] {s['label']}\n    {snippet}…")


@cli.command()
def study():
    """Show how many flashcards are due (review them in the web app)."""
    from brain import study as study_mod
    due = study_mod.count_due()
    total = len(study_mod.all_cards())
    click.echo(f"{due} of {total} flashcards due today." + (" Open http://127.0.0.1:5050/study/review to review." if due else ""))


@cli.command(name="install-app")
@click.option("--port", default=5050, help="Port the background server uses.")
def install_app(port):
    """macOS: add 'Second Brain' to Applications and start the server at login."""
    from brain import launcher
    try:
        paths = launcher.install(port=port)
    except RuntimeError as e:
        raise click.ClickException(str(e))
    click.echo(f"✓ App: {paths['app']}")
    click.echo(f"✓ Background server starts at login ({paths['agent']})")
    click.echo("Open “Second Brain” from Applications or Spotlight, and drag it to your Dock to keep it there.")


@cli.command(name="uninstall-app")
def uninstall_app():
    """Remove the app and the login service (your notes are untouched)."""
    from brain import launcher
    removed = launcher.uninstall()
    click.echo("Removed:\n  " + "\n  ".join(removed) if removed else "Nothing to remove.")


if __name__ == "__main__":
    cli()
