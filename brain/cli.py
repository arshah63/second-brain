from pathlib import Path

import click

from brain import db, storage
from brain.embeddings import embed


@click.group()
def cli():
    """Second Brain — a self-connecting personal knowledge base."""
    db.init_db()


def _index_note(path, post) -> None:
    """Embed a note's content and store/update it in the vector index."""
    title = post.get("title", "")
    text = f"{title}\n\n{post.content}"
    vector = embed(text)
    db.upsert_note(str(path), title, vector)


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
@click.option("--content", "-c", default=None, help="Note content (skip to open editor).")
def add(title, tags, content):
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

    path = storage.create_note(title, content, tag_list, content_format="markdown")
    click.echo(f"✓ Saved note: {path}")

    post = storage.read_note(path)
    _index_note(path, post)
    _print_related(path)


@cli.command(name="list")
def list_notes_cmd():
    """List all notes."""
    notes = storage.list_notes()
    if not notes:
        click.echo("No notes yet. Add one with `brain add -t \"Title\"`.")
        return
    for p in notes:
        post = storage.read_note(p)
        title = post.get("title", p.stem)
        created = post.get("created", "?")
        tags = post.get("tags", [])
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        click.echo(f"{created}  {title}{tag_str}  ({p.name})")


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
    click.echo(f"Created: {post.get('created')}  Tags: {', '.join(post.get('tags', []))}")
    click.echo("-" * 40)
    click.echo(post.content)
    _print_related(path)


@cli.command()
@click.argument("query")
@click.option("--content", "-c", required=True, help="New content to append or replace.")
@click.option("--append/--replace", default=True, help="Append to or replace note content.")
def edit(query, content, append):
    """Edit an existing note."""
    path = storage.find_note(query)
    if not path:
        click.echo(f"No note found matching '{query}'.")
        return
    post = storage.read_note(path)
    if append:
        new_content = post.content + "\n\n" + content
    else:
        new_content = content
    storage.update_note(
        path,
        title=post.get("title", path.stem),
        tags=post.get("tags", []),
        content=new_content,
        content_format=post.get("content_format", "markdown"),
    )
    click.echo(f"✓ Updated: {path}")

    updated_post = storage.read_note(path)
    _index_note(path, updated_post)
    _print_related(path)


@cli.command()
@click.argument("query")
@click.option("--yes", is_flag=True, help="Skip confirmation prompt.")
def delete(query, yes):
    """Delete a note."""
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
    path.unlink()
    db.delete_note(str(path))
    click.echo(f"✓ Deleted: {path}")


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
def reindex():
    """Re-embed every note and rebuild the vector index from scratch."""
    notes = storage.list_notes()
    if not notes:
        click.echo("No notes to index.")
        return
    with click.progressbar(notes, label="Indexing notes") as bar:
        for path in bar:
            post = storage.read_note(path)
            _index_note(path, post)
    click.echo(f"✓ Indexed {len(notes)} notes.")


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


if __name__ == "__main__":
    cli()
