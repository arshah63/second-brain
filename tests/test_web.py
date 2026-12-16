"""Web routes, request guard and the main user flows (Flask test client)."""
import io

import pytest

from conftest import make_pdf

H = {"Host": "127.0.0.1:5050"}


class _NowExecutor:
    """Run background indexing inline so tests are deterministic."""
    def submit(self, fn, *a, **k):
        fn(*a, **k)


@pytest.fixture()
def client(brain_env, monkeypatch):
    from brain import web
    monkeypatch.setattr(web, "_INDEXER", _NowExecutor())
    monkeypatch.setattr(web, "_queue_index_later", lambda p, delay=0: web._queue_index(p))
    web.app.config["TESTING"] = True
    return web.app.test_client()


def _new(client, title, html, folder=""):
    r = client.post("/new", data={"title": title, "content": html, "tags": "", "folder": folder}, headers=H)
    assert r.status_code == 302
    return r.headers["Location"].split("/note/", 1)[1]


def test_guard_blocks_cross_site_and_foreign_hosts(client):
    assert client.get("/", headers={"Host": "evil.test"}).status_code == 403
    r = client.post("/settings", data={"ai_provider": "off"}, headers={**H, "Origin": "https://evil.test"})
    assert r.status_code == 403
    r = client.post("/settings", data={"ai_provider": "off"}, headers={**H, "Origin": "http://127.0.0.1:5050"})
    assert r.status_code == 302


def test_note_flow_autosave_history_delete(client):
    nid = _new(client, "Born energy", "<p>Born energy of ions in a dielectric.</p>")
    page = client.get(f"/note/{nid}", headers=H)
    assert page.status_code == 200 and b"History" in page.data and b'form="delete-form"' in page.data
    r = client.post(f"/api/note/{nid}/autosave", json={"title": "Born energy", "tags": "a, b",
                    "content": "<p>Updated</p><script>bad()</script>"}, headers=H)
    assert r.json["ok"]
    from brain import storage
    path = client.application.view_functions  # noqa: keep import side effects
    note = [p for p in storage.list_notes() if "born" in p.name][0]
    assert "<script" not in note.read_text() and "Updated" in note.read_text()
    assert client.get(f"/note/{nid}/history", headers=H).status_code == 200
    assert client.post(f"/note/{nid}/delete", headers=H).status_code == 302
    assert not note.exists() and b"Born energy" in client.get("/trash", headers=H).data


def test_import_pdf_view_highlight_and_search(client, tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", ["Debye screening by mobile ions.", "Hydration of small cations."], title="Screening Paper")
    r = client.post("/import", data={"files": (open(pdf, "rb"), "p.pdf"), "folder": ""}, headers=H,
                    content_type="multipart/form-data")
    assert r.status_code == 302
    nid = r.headers["Location"].split("/note/", 1)[1]
    view = client.get(f"/note/{nid}", headers=H)
    assert b"pdf.min.mjs" in view.data and b"Screening Paper" in view.data
    assert client.get("/files/p.pdf", headers=H).status_code == 200
    assert client.get("/files/../settings.json", headers=H).status_code == 404
    r = client.post(f"/api/pdf/{nid}/highlight", json={"text": "<b>mobile ions</b>", "page": 1}, headers=H)
    assert r.json["ok"]
    edit = client.get(f"/note/{nid}?edit=1", headers=H).data
    assert b"&lt;b&gt;mobile ions" in edit and b"<b>mobile ions</b>" not in edit
    res = client.get("/?q=hydration+cations", headers=H).data
    assert b"Screening Paper" in res and b"p. 2" in res


def test_import_rejects_unsupported_files(client):
    r = client.post("/import?format=json", data={"files": (io.BytesIO(b"MZ..."), "virus.exe")}, headers=H,
                    content_type="multipart/form-data")
    assert r.json["notes"] == [] and "only PDF" in r.json["errors"][0]


def test_ask_palette_explain_and_study(client):
    a = _new(client, "Debye length", "<p>The <strong>Debye length</strong> is the screening distance of ions; salt shortens it.</p>")
    b = _new(client, "Lecture", "<h2>Screening</h2><p>Salt shortens the screening distance of ions.</p><h2>Admin</h2><p>Exam Friday.</p>")
    r = client.post("/api/ask", json={"q": "what does salt do to screening"}, headers=H)
    assert r.json["provider"] == "off" and r.json["sources"]
    assert any(x["title"] == "Debye length" for x in client.get("/api/palette?q=debye", headers=H).json)
    pairs = client.get(f"/api/explain?a={a}&b={b}", headers=H).json
    assert pairs and "Screening" in pairs[0]["b"]
    page = client.get(f"/study/note/{a}", headers=H)
    assert b"What is Debye length?" in page.data
    client.post(f"/study/note/{a}", data={"pick": ["0"], "front_0": "What is Debye length?",
                                         "back_0": "Screening distance", "source_0": "auto"}, headers=H)
    due = client.get("/api/study/due", headers=H).json
    assert len(due) == 1 and due[0]["note_title"] == "Debye length"
    assert client.post("/api/study/grade", json={"id": due[0]["id"], "grade": "good"}, headers=H).json["interval"] == 1
    assert client.get("/api/study/due", headers=H).json == []


def test_render_math_and_settings_pages(client):
    r = client.post("/api/render-math", json={"tex": "\\frac{1}{2}mv^2", "block": True}, headers=H)
    assert r.json["ok"] and r.json["html"].startswith("<img")
    bad = client.post("/api/render-math", json={"tex": "\\notacommand{", "block": False}, headers=H)
    assert bad.json["ok"] is False
    assert b"API key" in client.get("/settings", headers=H).data
    for url in ("/", "/ask", "/study", "/study/review", "/import", "/graph", "/api/graph", "/trash"):
        assert client.get(url, headers=H).status_code == 200, url
