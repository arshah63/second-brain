"""Local web UI for Second Brain."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading

from flask import Flask, jsonify, flash, redirect, render_template, request, url_for
import bleach
from bleach.css_sanitizer import CSSSanitizer

from brain import db, indexer, storage
from brain.graph import build_edges, build_neighborhood
from brain.renderer import render_content, editor_html, _math_img

app = Flask(__name__)
app.secret_key = "second-brain-local"

# Saving a note should never wait for the embedding model. One worker keeps
# writes ordered while letting the browser redirect immediately after disk I/O.
_INDEXER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="second-brain-index")
_INDEX_LOCK = threading.Lock()
_INDEX_STATUS: dict[str, str] = {}

NOTES_PER_PAGE = 30


_CSS_SANITIZER = CSSSanitizer(allowed_css_properties={
    "color", "background-color", "font-weight", "font-style", "text-decoration",
    "vertical-align", "font-size", "text-align",
})

_ALLOWED_TAGS = [
    "p", "br", "div", "span", "strong", "b", "em", "i", "u", "s",
    "sub", "sup", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol",
    "li", "blockquote", "pre", "code", "a", "hr", "img", "input",
    "table", "thead", "tbody", "tfoot", "tr", "th", "td",
]
_ALLOWED_ATTRS = {
    "span": ["style", "class", "data-math", "data-math-delim"],
    "ul": ["class"],
    "ol": ["class"],
    "li": ["class"],
    "input": ["type", "checked", "disabled", "class"],
    "a": ["href", "title", "target", "rel"],
    "img": ["src", "alt", "class"],
    "table": ["class"],
    "th": ["colspan", "rowspan", "class"],
    "td": ["colspan", "rowspan", "class"],
    "*": ["style"],
}
_ALLOWED_PROTOCOLS = ["http", "https", "mailto", "data"]

def _sanitize_editor_html(html: str) -> str:
    return bleach.clean(
        html,
        tags=_ALLOWED_TAGS,
        attributes=_ALLOWED_ATTRS,
        protocols=_ALLOWED_PROTOCOLS,
        strip=True,
        strip_comments=True,
        css_sanitizer=_CSS_SANITIZER,
    )


def _index_worker(path: Path) -> None:
    """Index one note file in the background (incremental; skips unchanged)."""
    key = str(path)
    with _INDEX_LOCK:
        _INDEX_STATUS[key] = "indexing"
    try:
        indexer.index_note_file(Path(path))
        with _INDEX_LOCK:
            _INDEX_STATUS[key] = "ready"
    except Exception as e:
        app.logger.warning("Failed to index note %s: %s", path, e)
        with _INDEX_LOCK:
            _INDEX_STATUS[key] = "error"


def _queue_index(path: Path) -> None:
    _INDEXER.submit(_index_worker, path)


def _note_id(path: Path) -> str:
    return str(path.relative_to(storage.NOTES_DIR).with_suffix("")).replace("\\", "/")


def _wiki_resolver(target: str) -> str | None:
    """[[Target]] → note URL, or None when no note has that title."""
    hit = indexer.resolve_target(target)
    if hit:
        return url_for("view_note", note_id=_note_id(Path(hit)))
    return None


def _note_view(path: Path) -> dict:
    post = storage.read_note(path)
    return {
        "id": _note_id(path),
        "title": post.get("title", path.stem),
        "tags": post.get("tags", []),
        "created": post.get("created", ""),
        "updated": post.get("updated", ""),
        "content": post.content,
        "content_format": post.get("content_format", "markdown"),
        "folder": storage.relative_folder(path),
    }


def _path_for_id(note_id: str) -> Path | None:
    """Resolve a URL note id without allowing paths outside NOTES_DIR."""
    try:
        candidate = (storage.NOTES_DIR / Path(note_id)).with_suffix(".md").resolve()
        notes_root = storage.NOTES_DIR.resolve()
        candidate.relative_to(notes_root)
    except (ValueError, OSError):
        return None
    return candidate if candidate.is_file() else None


def _folder_options() -> list[str]:
    return [str(p.relative_to(storage.NOTES_DIR)).replace("\\", "/") for p in storage.list_folders()]


def _rendered_note(path: Path) -> dict:
    view = _note_view(path)
    view["html"] = render_content(view["content"], view["content_format"], link_resolver=_wiki_resolver)
    view["editor_html"] = editor_html(view["content"], view["content_format"], link_resolver=_wiki_resolver)
    return view


def _meta_to_card(meta: dict) -> dict:
    return {
        "id": _note_id(Path(meta["path"])),
        "title": meta["title"],
        "tags": meta["tags"],
        "created": meta["created"],
        "updated": meta["updated"],
        "folder": meta["folder"],
    }


@app.route("/")
def index():
    query = request.args.get("q", "").strip()
    selected_folder = request.args.get("folder", "").strip().strip("/")
    try:
        page = max(1, int(request.args.get("page", "1") or "1"))
    except ValueError:
        page = 1

    # Metadata comes from the SQLite cache — listing never reads note files,
    # so the homepage stays fast with tens of thousands of notes.
    if query:
        hits = db.search_fts(query, limit=500, folder=selected_folder or None)
        total = len(hits)
        start = (page - 1) * NOTES_PER_PAGE
        notes = []
        for hit in hits[start:start + NOTES_PER_PAGE]:
            meta = db.get_file_meta(hit["path"])
            if not meta:
                continue
            card = _meta_to_card(meta)
            card["snippet"] = hit["snippet"]
            notes.append(card)
    else:
        total = db.count_files(selected_folder or None)
        notes = [
            _meta_to_card(m)
            for m in db.list_files(
                folder=selected_folder or None,
                limit=NOTES_PER_PAGE,
                offset=(page - 1) * NOTES_PER_PAGE,
            )
        ]

    folders = []
    for folder_path, count in db.folder_counts():
        if not folder_path:
            continue
        folders.append({"path": folder_path, "name": Path(folder_path).name, "count": count})

    pages = max(1, (total + NOTES_PER_PAGE - 1) // NOTES_PER_PAGE)

    return render_template(
        "index.html",
        notes=notes,
        query=query,
        folders=folders,
        selected_folder=selected_folder,
        page=page,
        pages=pages,
        total=total,
    )


@app.post("/folder")
def create_folder():
    name = request.form.get("name", "").strip()
    parent = request.form.get("parent", "").strip()
    if not name:
        flash("Give the folder a name first.")
        return redirect("/")
    try:
        storage.create_folder(name, parent=parent or None)
        flash(f"Folder '{name}' created.")
    except ValueError as exc:
        flash(str(exc))
    return redirect(url_for("index", folder=parent) if parent else "/")


@app.route("/new", methods=["GET", "POST"])
def new_note():
    if request.method == "POST":
        title = request.form["title"].strip()
        tags = [t.strip() for t in request.form.get("tags", "").split(",") if t.strip()]
        content = request.form.get("content", "").replace("\r\n", "\n")
        content = _sanitize_editor_html(content)
        folder = request.form.get("folder", "").strip()
        path = storage.create_note(title, content, tags, folder=folder or None, content_format="html")
        _queue_index(path)
        return redirect(url_for("view_note", note_id=_note_id(path)))
    prefill_title = request.args.get("title", "").strip()
    return render_template("edit.html", note=None, related=None, backlinks=None,
                           folders=_folder_options(), editor_html="",
                           prefill_title=prefill_title)


@app.route("/note/<path:note_id>", methods=["GET", "POST"])
def view_note(note_id):
    path = _path_for_id(note_id)
    if not path:
        return "Note not found", 404

    if request.method == "POST":
        title = request.form["title"].strip()
        tags = [t.strip() for t in request.form.get("tags", "").split(",") if t.strip()]
        content = request.form.get("content", "").replace("\r\n", "\n")
        content = _sanitize_editor_html(content)
        target_folder = request.form.get("folder", "").strip()
        old_path = path

        # Moving is optional; an empty folder means the root.
        current_folder = storage.relative_folder(path)
        if target_folder != current_folder:
            post = storage.read_note(path)
            target = storage.note_path(title or post.get("title", path.stem), folder=target_folder or None)
            # Keep the original filename so renaming and moving remain separate concepts.
            target = target.with_name(path.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target != path:
                target = target.with_name(f"{target.stem}-moved{target.suffix}")
            path.rename(target)
            db.delete_note(str(old_path))
            path = target

        storage.update_note(path, title=title, tags=tags, content=content, content_format="html")
        _queue_index(path)
        return redirect(url_for("view_note", note_id=_note_id(path)))

    note = _rendered_note(path)
    related_raw = db.find_related(str(path), top_k=5)
    related = [{"id": _note_id(Path(p)), "title": t, "similarity": s} for p, t, s in related_raw if Path(p).exists()]
    backlinks = [
        {"id": _note_id(Path(p)), "title": t}
        for p, t in db.get_backlinks(str(path)) if Path(p).exists()
    ]
    outgoing = [
        {"id": _note_id(Path(p)), "title": t}
        for p, t in db.get_outgoing_links(str(path)) if Path(p).exists()
    ]
    with _INDEX_LOCK:
        index_status = _INDEX_STATUS.get(str(path), "ready" if str(path) in db.all_indexed_paths() else "pending")
    return render_template(
        "edit.html",
        note=note,
        related=related,
        backlinks=backlinks,
        outgoing=outgoing,
        folders=_folder_options(),
        editor_html=note["editor_html"],
        index_status=index_status,
    )


@app.post("/note/<path:note_id>/delete")
def delete_note(note_id):
    """Soft-delete: move the note to the trash (restorable)."""
    path = _path_for_id(note_id)
    if path:
        storage.trash_note(path)
        db.delete_note(str(path))
        flash("Note moved to trash.")
    return redirect(url_for("trash_view"))


@app.route("/trash")
def trash_view():
    return render_template("trash.html", items=storage.list_trash())


@app.post("/trash/restore/<trash_id>")
def trash_restore(trash_id):
    dest = storage.restore_note(trash_id)
    if dest:
        _queue_index(dest)
        flash("Note restored.")
    else:
        flash("Could not restore that note.")
    return redirect(url_for("trash_view"))


@app.post("/trash/delete/<trash_id>")
def trash_delete(trash_id):
    storage.delete_trash_item(trash_id)
    flash("Note permanently deleted.")
    return redirect(url_for("trash_view"))


@app.post("/trash/empty")
def trash_empty():
    n = storage.empty_trash()
    flash(f"Trash emptied ({n} note{'s' if n != 1 else ''}).")
    return redirect(url_for("trash_view"))


@app.route("/api/render-math", methods=["POST"])
def render_math_api():
    """Render a LaTeX expression to an <img> immediately, so the equation
    button can show real typeset math the moment you insert it — instead of
    showing raw LaTeX text until the next save+reload.
    """
    data = request.get_json(silent=True) or {}
    tex = (data.get("tex") or "").strip()
    block = bool(data.get("block"))
    if not tex:
        return jsonify({"html": ""}), 400
    return jsonify({"html": _math_img(tex, block)})


@app.route("/api/search")
def search_api():
    """Lightweight title/body search for the graph focus box etc."""
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])
    results = db.search_fts(q, limit=10)
    return jsonify([{"id": _note_id(Path(r["path"])), "title": r["title"]} for r in results])


@app.route("/graph")
def graph_page():
    return render_template("graph.html")


@app.route("/api/graph")
def graph_api():
    focus_id = request.args.get("focus", "").strip()
    try:
        depth = min(3, max(1, int(request.args.get("depth", "2") or "2")))
    except ValueError:
        depth = 2

    total = db.count_files()
    focus_path = None
    if focus_id:
        p = _path_for_id(focus_id)
        if p:
            focus_path = str(p)

    mode = "full"
    focus_title = None
    if focus_path:
        mode = "neighborhood"
        nodes, edges = build_neighborhood(focus_path, depth=depth)
        focus_title = db.get_file_meta(focus_path)["title"] if db.get_file_meta(focus_path) else None
    elif total <= 2000:
        nodes, edges = build_edges(min_similarity=0.55, top_k=5)
    else:
        # Constellation mode: a full 50k-node graph is neither computable nor
        # viewable, so show the neighbourhood of the most recently updated note.
        mode = "neighborhood"
        recent = db.get_recent_updated(days=3650, limit=1)
        if recent:
            focus_path = recent[0]
            nodes, edges = build_neighborhood(focus_path, depth=depth)
            meta = db.get_file_meta(focus_path)
            focus_title = meta["title"] if meta else None
        else:
            nodes, edges = [], []

    for n in nodes:
        n["folder"] = storage.relative_folder(Path(n["path"]))

    # Include notes that have just been saved but whose background embedding has
    # not finished yet, so the graph immediately acknowledges their existence.
    if mode == "full":
        known = {n["path"] for n in nodes}
        for meta in db.list_files(limit=100000):
            if meta["path"] not in known and str(meta["path"]) not in db.all_indexed_paths():
                nodes.append({
                    "id": len(nodes),
                    "title": meta["title"],
                    "path": meta["path"],
                    "folder": meta["folder"],
                    "pending": True,
                })

    indexed = db.all_indexed_paths()
    return jsonify({
        "nodes": [
            {"id": n["id"], "title": n["title"], "path": _note_id(Path(n["path"])),
             "folder": n["folder"], "pending": n.get("pending", False)}
            for n in nodes
        ],
        "edges": edges,
        "indexed": len(indexed),
        "total": total,
        "mode": mode,
        "focus": _note_id(Path(focus_path)) if focus_path else None,
        "focus_title": focus_title,
    })


def _sync_all_if_needed() -> None:
    # Incremental: only new/changed notes are embedded. Runs in the single
    # background worker so the server is responsive immediately.
    _INDEXER.submit(indexer.sync_all)


def run(host="127.0.0.1", port=5050, open_browser=True):
    db.init_db()
    _sync_all_if_needed()
    if open_browser:
        import threading as _threading
        import webbrowser
        _threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    app.run(host=host, port=port, debug=False)
