"""Local web UI for Second Brain."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading

from flask import Flask, jsonify, flash, redirect, render_template, request, url_for
import bleach
from bleach.css_sanitizer import CSSSanitizer

from brain import db, storage
from brain.embeddings import embed
from brain.graph import build_edges
from brain.renderer import render_content, editor_html, _math_img

app = Flask(__name__)
app.secret_key = "second-brain-local"

# Saving a note should never wait for the embedding model. One worker keeps
# writes ordered while letting the browser redirect immediately after disk I/O.
_INDEXER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="second-brain-index")
_INDEX_LOCK = threading.Lock()
_INDEX_STATUS: dict[str, str] = {}


_CSS_SANITIZER = CSSSanitizer(allowed_css_properties={
    "color", "background-color", "font-weight", "font-style", "text-decoration",
    "vertical-align", "font-size", "text-align",
})

_ALLOWED_TAGS = [
    "p", "br", "div", "span", "strong", "b", "em", "i", "u", "s",
    "sub", "sup", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol",
    "li", "blockquote", "pre", "code", "a", "hr", "img", "input",
]
_ALLOWED_ATTRS = {
    "span": ["style", "class", "data-math", "data-math-delim"],
    "ul": ["class"],
    "ol": ["class"],
    "li": ["class"],
    "input": ["type", "checked", "disabled", "class"],
    "a": ["href", "title", "target", "rel"],
    "img": ["src", "alt", "class"],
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


def _index_note(path: Path, post) -> None:
    """Embed a note and update the vector index in the background."""
    key = str(path)
    with _INDEX_LOCK:
        _INDEX_STATUS[key] = "indexing"
    try:
        title = post.get("title", "")
        raw = post.content
        if post.get("content_format", "markdown") == "html":
            raw = re.sub(r"<[^>]+>", " ", raw)
            raw = re.sub(r"\s+", " ", raw).strip()
        text = f"{title}\n\n{raw}"
        vector = embed(text)
        db.upsert_note(key, title, vector)
        with _INDEX_LOCK:
            _INDEX_STATUS[key] = "ready"
    except Exception as e:
        app.logger.warning("Failed to index note %s: %s", path, e)
        with _INDEX_LOCK:
            _INDEX_STATUS[key] = "error"


def _queue_index(path: Path) -> None:
    post = storage.read_note(path)
    _INDEXER.submit(_index_note, path, post)


def _note_id(path: Path) -> str:
    return str(path.relative_to(storage.NOTES_DIR).with_suffix("")).replace("\\", "/")


def _note_view(path: Path) -> dict:
    post = storage.read_note(path)
    return {
        "id": _note_id(path),
        "title": post.get("title", path.stem),
        "tags": post.get("tags", []),
        "created": post.get("created", ""),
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
    view["html"] = render_content(view["content"], view["content_format"])
    view["editor_html"] = editor_html(view["content"], view["content_format"])
    return view


@app.route("/")
def index():
    query = request.args.get("q", "").strip()
    selected_folder = request.args.get("folder", "").strip().strip("/")
    notes = []
    for path in reversed(storage.list_notes()):
        view = _note_view(path)
        if selected_folder and view["folder"] != selected_folder:
            continue
        if query:
            haystack = (view["title"] + " " + view["content"] + " " + " ".join(view["tags"])).lower()
            if query.lower() not in haystack:
                continue
        notes.append(view)

    folders = []
    for folder_path in storage.list_folders():
        rel = str(folder_path.relative_to(storage.NOTES_DIR)).replace("\\", "/")
        count = sum(1 for p in storage.list_notes() if storage.relative_folder(p) == rel)
        folders.append({"path": rel, "name": folder_path.name, "count": count})

    return render_template(
        "index.html",
        notes=notes,
        query=query,
        folders=folders,
        selected_folder=selected_folder,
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
    return render_template("edit.html", note=None, related=None, folders=_folder_options(), editor_html="")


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
    with _INDEX_LOCK:
        index_status = _INDEX_STATUS.get(str(path), "ready" if str(path) in db.all_indexed_paths() else "pending")
    return render_template(
        "edit.html",
        note=note,
        related=related,
        folders=_folder_options(),
        editor_html=note["editor_html"],
        index_status=index_status,
    )


@app.route("/note/<path:note_id>/delete")
def delete_note(note_id):
    path = _path_for_id(note_id)
    if path:
        db.delete_note(str(path))
        path.unlink()
    return redirect("/")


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


@app.route("/graph")
def graph_page():
    return render_template("graph.html")


@app.route("/api/graph")
def graph_api():
    vectors = db.get_all_vectors()
    indexed = {path for path, _, _ in vectors}
    nodes, edges = build_edges(min_similarity=0.55, top_k=5)

    for n in nodes:
        n["folder"] = storage.relative_folder(Path(n["path"]))

    # Include notes that have just been saved but whose background embedding has
    # not finished yet, so the graph immediately acknowledges their existence.
    known = {n["path"] for n in nodes}
    for path in storage.list_notes():
        if str(path) not in known:
            nodes.append({
                "id": len(nodes),
                "title": storage.read_note(path).get("title", path.stem),
                "path": str(path),
                "folder": storage.relative_folder(path),
                "pending": True,
            })

    return jsonify({
        "nodes": [
            {"id": n["id"], "title": n["title"], "path": _note_id(Path(n["path"])),
             "folder": n["folder"], "pending": n.get("pending", False)}
            for n in nodes
        ],
        "edges": edges,
        "indexed": len(indexed),
        "total": len(storage.list_notes()),
    })


def _reindex_all_if_needed() -> None:
    indexed = db.all_indexed_paths()
    for path in storage.list_notes():
        if str(path) not in indexed:
            _queue_index(path)


def run(host="127.0.0.1", port=5050, open_browser=True):
    db.init_db()
    _reindex_all_if_needed()
    if open_browser:
        import threading as _threading
        import webbrowser
        _threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    app.run(host=host, port=port, debug=False)
