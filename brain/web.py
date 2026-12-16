"""Local web UI for Second Brain."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import urlparse
import re
import tempfile
import threading

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)

from brain import ask as ask_mod
from brain import db, indexer, pdfs, search, settings, storage, study
from brain.graph import build_edges, build_neighborhood
from brain.renderer import _math_img, editor_html, render_content
from brain.sanitize import clean_html

app = Flask(__name__)
app.secret_key = "second-brain-local"
app.config["MAX_CONTENT_LENGTH"] = (pdfs.MAX_PDF_MB + 20) * 1024 * 1024
# Card text is stored as HTML; editable text boxes should show the plain text.
from html import unescape as _unescape
app.jinja_env.filters["unhtml"] = lambda s: _unescape(s or "")

# Saving a note should never wait for the embedding model. One worker keeps
# writes ordered while letting the browser redirect immediately after disk I/O.
_INDEXER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="second-brain-index")
_INDEX_LOCK = threading.Lock()
_INDEX_STATUS: dict[str, str] = {}
_DEBOUNCE: dict[str, threading.Timer] = {}

NOTES_PER_PAGE = 30
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def _sanitize_editor_html(html: str) -> str:
    return clean_html(html)


# ---------------------------------------------------------------------------
# Request guard: this server holds your notes and (optionally) an API key, so
# other websites must not be able to drive it from your browser.
# ---------------------------------------------------------------------------

@app.before_request
def _guard():
    host = (request.host or "").rsplit(":", 1)[0] if not (request.host or "").startswith("[") else request.host.split("]")[0] + "]"
    if host not in ALLOWED_HOSTS:
        abort(403)  # blocks DNS-rebinding: a page pretending to be localhost
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        source = request.headers.get("Origin") or request.headers.get("Referer")
        if source and source != "null":
            src_host = urlparse(source).netloc
            if src_host != request.host:
                abort(403)  # a cross-site form or fetch (CSRF)
        elif source == "null":
            abort(403)


@app.context_processor
def _globals():
    return {"cards_due": study.count_due(), "today": date.today().isoformat()}


# ---------------------------------------------------------------------------
# Background indexing
# ---------------------------------------------------------------------------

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
    with _INDEX_LOCK:
        _INDEX_STATUS[str(path)] = "pending"
    _INDEXER.submit(_index_worker, path)


def _queue_index_later(path: Path, delay: float = 20.0) -> None:
    """Index after typing pauses — autosave runs every couple of seconds and
    re-embedding on each one would be wasted work."""
    key = str(path)
    with _INDEX_LOCK:
        old = _DEBOUNCE.pop(key, None)
        if old:
            old.cancel()
        timer = threading.Timer(delay, lambda: (_DEBOUNCE.pop(key, None), _queue_index(Path(key))))
        timer.daemon = True
        _DEBOUNCE[key] = timer
        timer.start()


def _index_state(path: Path) -> dict:
    key = str(path)
    progress = indexer.PROGRESS.get(key)
    with _INDEX_LOCK:
        status = _INDEX_STATUS.get(key)
    if status is None:
        status = "ready" if key in db.all_indexed_paths() else "pending"
    return {"status": status, "progress": dict(progress) if progress else None}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _note_id(path: Path) -> str:
    return str(Path(path).relative_to(storage.NOTES_DIR).with_suffix("")).replace("\\", "/")


def _note_url(path, page=None) -> str:
    url = url_for("view_note", note_id=_note_id(Path(path)))
    return f"{url}?page={page}" if page else url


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
        "uid": str(post.get("id") or ""),
        "title": post.get("title", path.stem),
        "tags": post.get("tags", []),
        "created": post.get("created", ""),
        "updated": post.get("updated", ""),
        "content": post.content,
        "content_format": post.get("content_format", "markdown"),
        "folder": storage.relative_folder(path),
        "kind": "pdf" if post.get("type") == "pdf" else "note",
        "source_file": post.get("source_file"),
        "original_name": post.get("original_name"),
        "pages": post.get("pages"),
        "authors": post.get("authors"),
        "doi": post.get("doi"),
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
        "kind": meta.get("kind", "note"),
    }


def _form_tags() -> list[str]:
    return [t.strip() for t in request.form.get("tags", "").split(",") if t.strip()]


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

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
        hits = search.hybrid_search(query, limit=200, folder=selected_folder or None)
        total = len(hits)
        start = (page - 1) * NOTES_PER_PAGE
        notes = []
        for hit in hits[start:start + NOTES_PER_PAGE]:
            meta = db.get_file_meta(hit["path"])
            if not meta:
                continue
            card = _meta_to_card(meta)
            card.update(snippet=hit["snippet"], match=hit["match"], hit_page=hit["page"])
            notes.append(card)
    else:
        total = db.count_files(selected_folder or None)
        notes = [
            _meta_to_card(m)
            for m in db.list_files(folder=selected_folder or None, limit=NOTES_PER_PAGE,
                                   offset=(page - 1) * NOTES_PER_PAGE)
        ]

    folders = []
    for folder_path, count in db.folder_counts():
        if not folder_path:
            continue
        folders.append({"path": folder_path, "name": Path(folder_path).name, "count": count})
    known = {f["path"] for f in folders}
    for folder_path in _folder_options():  # empty folders too
        if folder_path not in known:
            folders.append({"path": folder_path, "name": Path(folder_path).name, "count": 0})
    folders.sort(key=lambda f: f["path"].lower())

    pages = max(1, (total + NOTES_PER_PAGE - 1) // NOTES_PER_PAGE)
    return render_template("index.html", notes=notes, query=query, folders=folders,
                           selected_folder=selected_folder, page=page, pages=pages, total=total)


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
        content = _sanitize_editor_html(request.form.get("content", "").replace("\r\n", "\n"))
        folder = request.form.get("folder", "").strip()
        path = storage.create_note(title, content, _form_tags(), folder=folder or None, content_format="html")
        _queue_index(path)
        return redirect(url_for("view_note", note_id=_note_id(path)))

    prefill_title = request.args.get("title", "").strip()
    prefill_html = ""
    # "New note from this highlight" in the PDF viewer.
    quote = request.args.get("quote", "").strip()
    src = _path_for_id(request.args.get("from", "")) if request.args.get("from") else None
    if quote:
        prefill_html = f"<blockquote>{escape(quote[:4000])}</blockquote>"
        if src:
            src_title = storage.read_note(src).get("title", src.stem)
            page = request.args.get("page", "")
            where = f", p. {escape(page)}" if page.isdigit() else ""
            prefill_html += f"<p>Source: [[{escape(str(src_title))}]]{where}</p><p><br></p>"
    return render_template("edit.html", note=None, related=None, backlinks=None,
                           folders=_folder_options(), editor_html=prefill_html,
                           prefill_title=prefill_title,
                           prefill_folder=request.args.get("folder", ""))


@app.route("/note/<path:note_id>", methods=["GET", "POST"])
def view_note(note_id):
    path = _path_for_id(note_id)
    if not path:
        return "Note not found", 404

    if request.method == "POST":
        title = request.form["title"].strip()
        content = _sanitize_editor_html(request.form.get("content", "").replace("\r\n", "\n"))
        target_folder = request.form.get("folder", "").strip()
        old_path = path

        # Moving is optional; an empty folder means the root.
        current_folder = storage.relative_folder(path)
        if target_folder != current_folder:
            target = storage.note_path(title or storage.read_note(path).get("title", path.stem),
                                       folder=target_folder or None)
            # Keep the original filename so renaming and moving remain separate concepts.
            target = storage.unique_path(target.with_name(path.name))
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            db.delete_note(str(old_path))
            path = target

        storage.update_note(path, title=title, tags=_form_tags(), content=content, content_format="html")
        _queue_index(path)
        return redirect(url_for("view_note", note_id=_note_id(path)))

    note = _rendered_note(path)
    key = str(path)
    related = [{"id": _note_id(Path(p)), "title": t, "similarity": s}
               for p, t, s in db.find_related(key, top_k=6) if Path(p).exists()]
    backlinks = [{"id": _note_id(Path(p)), "title": t} for p, t in db.get_backlinks(key) if Path(p).exists()]
    outgoing = [{"id": _note_id(Path(p)), "title": t} for p, t in db.get_outgoing_links(key) if Path(p).exists()]
    state = _index_state(path)

    if note["kind"] == "pdf" and request.args.get("edit") != "1":
        return render_template("pdf.html", note=note, related=related, backlinks=backlinks,
                               index_state=state, start_page=request.args.get("page", "1"))

    pdf_pages = []
    if note["kind"] != "pdf":
        try:
            pdf_pages = search.related_pdf_passages(key, k=4)
        except Exception as e:
            app.logger.warning("related PDF passages failed: %s", e)
        for p in pdf_pages:
            p["url"] = _note_url(p["path"], p["page"])
            p["excerpt"] = escape(p["text"][:220] + ("…" if len(p["text"]) > 220 else ""))
    return render_template(
        "edit.html", note=note, related=related, backlinks=backlinks, outgoing=outgoing,
        pdf_pages=pdf_pages, folders=_folder_options(), editor_html=note["editor_html"],
        index_status=state["status"], card_count=len(study.cards_for_note(note["uid"])) if note["uid"] else 0,
    )


@app.post("/api/note/<path:note_id>/autosave")
def autosave_note(note_id):
    """Save while typing (no folder moves; those happen on Save)."""
    path = _path_for_id(note_id)
    if not path:
        return jsonify({"ok": False, "error": "Note not found"}), 404
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()
    if not title:
        return jsonify({"ok": False, "error": "A note needs a title"}), 400
    content = _sanitize_editor_html((data.get("content") or "").replace("\r\n", "\n"))
    tags = [t.strip() for t in (data.get("tags") or "").split(",") if t.strip()]
    storage.update_note(path, title=title, tags=tags, content=content, content_format="html", snapshot="autosave")
    _queue_index_later(path)
    return jsonify({"ok": True, "saved_at": date.today().isoformat()})


@app.post("/note/<path:note_id>/delete")
def delete_note(note_id):
    """Soft-delete: move the note to the trash (restorable)."""
    path = _path_for_id(note_id)
    if path:
        storage.trash_note(path)
        db.delete_note(str(path))
        flash("Note moved to trash.")
    return redirect(url_for("trash_view"))


# ---------------------------------------------------------------------------
# Version history
# ---------------------------------------------------------------------------

@app.route("/note/<path:note_id>/history")
def note_history(note_id):
    path = _path_for_id(note_id)
    if not path:
        return "Note not found", 404
    uid = storage.ensure_uid(path)
    note = _note_view(path)
    selected = request.args.get("v")
    preview = None
    if selected:
        old = storage.read_version(uid, selected)
        if old is not None:
            preview = {"version": selected, "title": old.get("title", ""),
                       "html": render_content(old.content, old.get("content_format", "html"),
                                              link_resolver=_wiki_resolver)}
    return render_template("history.html", note=note, versions=storage.list_versions(uid), preview=preview)


@app.post("/note/<path:note_id>/history/<version>/restore")
def restore_history(note_id, version):
    path = _path_for_id(note_id)
    if not path:
        return "Note not found", 404
    if storage.restore_version(path, version):
        _queue_index(path)
        flash("Version restored. The version you replaced is saved in the history too.")
    else:
        flash("That version couldn't be found.")
    return redirect(url_for("view_note", note_id=_note_id(path)))


# ---------------------------------------------------------------------------
# Trash
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Import (PDF, Markdown, text) and stored files
# ---------------------------------------------------------------------------

@app.route("/import", methods=["GET", "POST"])
def import_files():
    if request.method == "GET":
        return render_template("import.html", folders=_folder_options())
    folder = request.form.get("folder", "").strip() or None
    tags = _form_tags()
    created, errors = [], []
    for upload in request.files.getlist("files"):
        name = Path(upload.filename or "").name
        if not name:
            continue
        suffix = Path(name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            upload.save(tmp)
            tmp_path = Path(tmp.name)
        try:
            if suffix == ".pdf":
                note, is_new = pdfs.import_pdf(tmp_path, name, folder=folder, tags=tags, move=True)
                if not is_new:
                    errors.append(f"{name} was already imported")
            elif suffix in (".md", ".markdown", ".txt"):
                note = pdfs.import_text_file(tmp_path, name, folder=folder)
            else:
                errors.append(f"{name}: only PDF, Markdown and text files can be imported")
                continue
            created.append(note)
            _queue_index(note)
        except ValueError as e:
            errors.append(str(e))
        finally:
            tmp_path.unlink(missing_ok=True)

    if request.accept_mimetypes.best == "application/json" or request.args.get("format") == "json":
        return jsonify({"notes": [{"id": _note_id(p), "url": _note_url(p)} for p in created], "errors": errors})
    for e in errors:
        flash(e)
    if len(created) == 1:
        return redirect(_note_url(created[0]))
    if created:
        flash(f"Imported {len(created)} files. They're being indexed in the background.")
    return redirect(url_for("index", folder=folder) if folder else url_for("import_files"))


@app.route("/files/<path:name>")
def stored_file(name):
    f = storage.file_path(name)
    if not f or not f.is_file():
        abort(404)
    return send_from_directory(storage.files_dir(), name, mimetype="application/pdf" if f.suffix == ".pdf" else None)


@app.post("/api/pdf/<path:note_id>/highlight")
def save_highlight(note_id):
    """Append a highlighted passage (with its page) to the PDF's note."""
    path = _path_for_id(note_id)
    if not path:
        return jsonify({"ok": False}), 404
    data = request.get_json(silent=True) or {}
    text = " ".join((data.get("text") or "").split())[:4000]
    try:
        page = int(data.get("page") or 0)
    except (TypeError, ValueError):
        page = 0
    if not text:
        return jsonify({"ok": False, "error": "Nothing selected"}), 400
    post = storage.read_note(path)
    body = post.content or ""
    link = f' <a href="{_note_url(path, page)}">p. {page}</a>' if page else ""
    if "<h3>Highlights</h3>" not in body:
        body += "<h3>Highlights</h3>"
    body += f"<blockquote>{escape(text)}{link}</blockquote>"
    storage.update_note(path, content=clean_html(body), content_format="html")
    _queue_index(path)
    return jsonify({"ok": True, "count": body.count("<blockquote>")})


@app.route("/api/index-status/<path:note_id>")
def index_status(note_id):
    path = _path_for_id(note_id)
    if not path:
        return jsonify({"status": "missing"}), 404
    return jsonify(_index_state(path))


# ---------------------------------------------------------------------------
# Search, explanations, command bar
# ---------------------------------------------------------------------------

@app.route("/api/render-math", methods=["POST"])
def render_math_api():
    """Render a LaTeX expression to an <img> for live preview / instant insert."""
    data = request.get_json(silent=True) or {}
    tex = (data.get("tex") or "").strip()
    block = bool(data.get("block"))
    if not tex:
        return jsonify({"html": "", "ok": False}), 400
    html = _math_img(tex, block)
    return jsonify({"html": html, "ok": html.startswith("<img")})


@app.route("/api/search")
def search_api():
    """Lightweight search for the graph focus box."""
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])
    results = db.search_fts(q, limit=10)
    return jsonify([{"id": _note_id(Path(r["path"])), "title": r["title"]} for r in results])


@app.route("/api/palette")
def palette_api():
    """Results for the ⌘K command bar: title matches first, then meaning/keyword hits."""
    q = request.args.get("q", "").strip()
    if not q:
        recent = db.list_files(limit=6)
        return jsonify([{"title": m["title"], "url": _note_url(m["path"]), "kind": m.get("kind", "note"),
                         "hint": "Recent"} for m in recent])
    out, seen = [], set()
    for path, title in db.search_titles(q, limit=5):
        seen.add(path)
        meta = db.get_file_meta(path) or {}
        out.append({"title": title, "url": _note_url(path), "kind": meta.get("kind", "note"), "hint": "Title"})
    for r in search.hybrid_search(q, limit=8):
        if r["path"] in seen:
            continue
        seen.add(r["path"])
        hint = f"p. {r['page']}" if r["page"] else ("Meaning" if r["match"] == "meaning" else "Text")
        out.append({"title": r["title"], "url": _note_url(r["path"], r["page"]), "kind": r["kind"], "hint": hint})
    return jsonify(out[:10])


@app.route("/api/explain")
def explain_api():
    a, b = _path_for_id(request.args.get("a", "")), _path_for_id(request.args.get("b", ""))
    if not a or not b:
        return jsonify([]), 404
    pairs = search.explain(str(a), str(b))
    return jsonify([{
        "a": escape(p["a"][:300]), "b": escape(p["b"][:300]), "similarity": round(p["similarity"], 2),
        "b_url": _note_url(b, p["b_page"]), "b_page": p["b_page"],
    } for p in pairs])


# ---------------------------------------------------------------------------
# Ask your notes
# ---------------------------------------------------------------------------

@app.route("/ask")
def ask_page():
    scope = _path_for_id(request.args.get("scope", "")) if request.args.get("scope") else None
    scope_title = storage.read_note(scope).get("title") if scope else None
    return render_template("ask.html", q=request.args.get("q", ""), provider=ask_mod.active_provider(),
                           scope=request.args.get("scope", "") if scope else "", scope_title=scope_title)


@app.post("/api/ask")
def ask_api():
    data = request.get_json(silent=True) or {}
    question = (data.get("q") or "").strip()[:2000]
    scope = _path_for_id(data.get("scope") or "") if data.get("scope") else None
    result = ask_mod.ask(question, scope_path=str(scope) if scope else None)

    def url_for_source(s):
        return _note_url(s["path"], s["page"])

    return jsonify({
        "provider": result["provider"],
        "error": result["error"],
        "answer_html": ask_mod.render_answer(result["answer"], result["sources"], url_for_source)
                       if result["answer"] else None,
        "sources": [{"n": s["n"], "title": s["title"], "page": s["page"], "kind": s["kind"],
                     "url": url_for_source(s), "excerpt": escape(s["text"][:400])} for s in result["sources"]],
    })


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@app.route("/settings", methods=["GET", "POST"])
def settings_page():
    if request.method == "POST":
        updates = {
            "ai_provider": request.form.get("ai_provider", "auto"),
            "anthropic_model": request.form.get("anthropic_model", "").strip() or settings.DEFAULTS["anthropic_model"],
            "ollama_url": request.form.get("ollama_url", "").strip() or settings.DEFAULTS["ollama_url"],
            "ollama_model": request.form.get("ollama_model", "").strip() or settings.DEFAULTS["ollama_model"],
        }
        new_key = request.form.get("anthropic_api_key", "").strip()
        if new_key:
            updates["anthropic_api_key"] = new_key
        if request.form.get("clear_key"):
            updates["anthropic_api_key"] = ""
        settings.save(updates)
        flash("Settings saved.")
        return redirect(url_for("settings_page"))
    return render_template("settings.html", cfg=settings.load(), masked_key=settings.masked_key(),
                           key_from_env=settings.key_from_env(), provider=ask_mod.active_provider(),
                           providers=settings.PROVIDERS)


@app.post("/api/settings/test")
def settings_test():
    provider = ask_mod.active_provider()
    if provider == "off":
        return jsonify({"ok": False, "provider": provider,
                        "message": "No model is available: add a Claude API key or start Ollama."})
    try:
        reply = ask_mod.complete("Reply with exactly: OK", "Connection test", provider, max_tokens=10)
        return jsonify({"ok": True, "provider": provider, "message": f"Connected. The model replied: {reply[:40]}"})
    except ask_mod.AskError as e:
        return jsonify({"ok": False, "provider": provider, "message": str(e)})


# ---------------------------------------------------------------------------
# Study mode
# ---------------------------------------------------------------------------

def _card_view(card: dict) -> dict:
    return {**card, "front_html": render_content(card["front"], "html"),
            "back_html": render_content(card["back"], "html")}


def _card_note(card: dict) -> dict | None:
    meta = db.get_meta_by_uid(card["note_uid"]) or db.get_file_meta(card["note_path"])
    return meta


@app.route("/study")
def study_home():
    decks: dict[str, dict] = {}
    for card in study.all_cards():
        meta = _card_note(card)
        folder = meta["folder"] if meta else ""
        deck = decks.setdefault(folder, {"folder": folder, "name": folder or "No folder", "total": 0, "due": 0})
        deck["total"] += 1
        if card["due"] <= date.today().isoformat():
            deck["due"] += 1
    return render_template("study.html", decks=sorted(decks.values(), key=lambda d: d["name"].lower()))


@app.route("/study/review")
def study_review():
    return render_template("review.html", deck=request.args.get("deck"))


@app.route("/api/study/due")
def study_due():
    deck = request.args.get("deck")
    cards = study.due_cards()
    out = []
    for card in cards:
        meta = _card_note(card)
        if deck is not None and (meta["folder"] if meta else "") != deck:
            continue
        v = _card_view(card)
        out.append({"id": v["id"], "front": v["front_html"], "back": v["back_html"],
                    "note_title": meta["title"] if meta else "",
                    "note_url": _note_url(meta["path"]) if meta and Path(meta["path"]).exists() else None})
    return jsonify(out)


@app.post("/api/study/grade")
def study_grade():
    data = request.get_json(silent=True) or {}
    try:
        card = study.grade_card(int(data.get("id")), str(data.get("grade")))
    except (TypeError, ValueError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    if not card:
        return jsonify({"ok": False}), 404
    return jsonify({"ok": True, "due": card["due"], "interval": card["interval"]})


@app.route("/study/note/<path:note_id>", methods=["GET", "POST"])
def study_note(note_id):
    path = _path_for_id(note_id)
    if not path:
        return "Note not found", 404
    uid = storage.ensure_uid(path)
    _queue_index(path)  # so the index learns the note's id
    note = _note_view(path)
    if request.method == "POST":
        chosen = []
        for i in request.form.getlist("pick"):
            front, back = request.form.get(f"front_{i}", ""), request.form.get(f"back_{i}", "")
            chosen.append({"front": clean_html(front), "back": clean_html(back),
                           "source": request.form.get(f"source_{i}", "auto")})
        n = study.add_cards(uid, str(path), chosen)
        flash(f"Added {n} card{'s' if n != 1 else ''}.")
        return redirect(url_for("study_note", note_id=note_id))
    existing = [_card_view(c) for c in study.cards_for_note(uid)]
    have = {c["front"] for c in existing}
    suggestions = [dict(s, preview=render_content(s["back"], "html"))
                   for s in study.suggest_cards(note["title"], note["content"], note["content_format"])
                   if s["front"] not in have]
    return render_template("study_note.html", note=note, suggestions=suggestions, existing=existing,
                           ai_ready=ask_mod.active_provider() != "off")


@app.post("/api/study/note/<path:note_id>/ai")
def study_ai(note_id):
    path = _path_for_id(note_id)
    if not path:
        return jsonify({"error": "Note not found"}), 404
    note = _note_view(path)
    text = indexer.strip_to_text(note["content"], note["content_format"])
    if note["kind"] == "pdf":
        text = " ".join(c["text"] for c in db.chunks_for(str(path))[:40]) or text
    try:
        cards = study.suggest_cards_ai(note["title"], text)
    except ask_mod.AskError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"cards": cards})


@app.post("/api/study/card/<int:card_id>/delete")
def study_delete_card(card_id):
    study.delete_card(card_id)
    return jsonify({"ok": True})


@app.post("/api/study/card/<int:card_id>")
def study_update_card(card_id):
    data = request.get_json(silent=True) or {}
    study.update_card(card_id, clean_html(data.get("front", "")), clean_html(data.get("back", "")))
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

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
        meta = db.get_file_meta(focus_path)
        focus_title = meta["title"] if meta else None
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

    metas = db.metas_for([n["path"] for n in nodes])
    for n in nodes:
        n["folder"] = storage.relative_folder(Path(n["path"]))
        n["kind"] = metas.get(n["path"], {}).get("kind", "note")

    indexed = db.all_indexed_paths()
    # Include notes that have just been saved but whose background embedding has
    # not finished yet, so the graph immediately acknowledges their existence.
    if mode == "full":
        known = {n["path"] for n in nodes}
        for meta in db.list_files(limit=100000):
            if meta["path"] not in known and str(meta["path"]) not in indexed:
                nodes.append({"id": len(nodes), "title": meta["title"], "path": meta["path"],
                              "folder": meta["folder"], "kind": meta.get("kind", "note"), "pending": True})

    return jsonify({
        "nodes": [
            {"id": n["id"], "title": n["title"], "path": _note_id(Path(n["path"])),
             "folder": n["folder"], "kind": n.get("kind", "note"), "pending": n.get("pending", False)}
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
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    app.run(host=host, port=port, debug=False, threaded=True)
