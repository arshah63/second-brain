"""Ask: provider selection, exact API requests (against local stand-in servers), citations."""
import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


class _Stub(BaseHTTPRequestHandler):
    requests = []
    reply = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        data = json.dumps(_Stub.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # Ollama's /api/tags health check
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"models":[]}')

    def log_message(self, *a):
        pass


@pytest.fixture()
def stub_server():
    _Stub.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture()
def vault(brain_env):
    from brain import indexer, storage
    storage.create_note("Debye length", "<p>The Debye length is the screening distance of mobile ions. Salt shortens it.</p>")
    storage.create_note("Born energy", "<p>Born energy: free energy of an ion moved into a dielectric.</p>")
    indexer.sync_all()
    return brain_env


def test_settings_file_is_private_and_env_key_wins(brain_env, monkeypatch):
    from brain import settings
    settings.save({"anthropic_api_key": "sk-ant-stored-1234567890", "bogus": "ignored"})
    path = brain_env["data"] / "settings.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert "bogus" not in json.loads(path.read_text())
    assert settings.masked_key().endswith("7890") and "stored" not in settings.masked_key()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert settings.anthropic_key() == "sk-env"


def test_no_model_returns_passages_only(vault, monkeypatch):
    from brain import ask, settings
    settings.save({"ai_provider": "off"})
    r = ask.ask("What shortens the Debye length?")
    assert r["provider"] == "off" and r["answer"] is None
    assert r["sources"][0]["title"] == "Debye length"


def test_claude_request_format_and_citations(vault, stub_server, monkeypatch):
    from brain import ask, settings
    settings.save({"ai_provider": "anthropic", "anthropic_api_key": "sk-ant-test", "anthropic_model": "claude-test"})
    monkeypatch.setattr(ask, "ANTHROPIC_URL", stub_server + "/v1/messages")
    _Stub.reply = {"content": [{"type": "text", "text": "Salt shortens it [1]. <script>x</script>"}]}
    r = ask.ask("What shortens the Debye length?")
    req = _Stub.requests[-1]
    assert req["headers"]["x-api-key"] == "sk-ant-test" and req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["body"]["model"] == "claude-test" and "Debye length" in req["body"]["messages"][0]["content"]
    assert "only the excerpts" in req["body"]["system"]
    html = ask.render_answer(r["answer"], r["sources"], lambda s: f"/note/{s['n']}")
    assert '<a class="cite" href="/note/1"' in html and "<script" not in html


def test_ollama_request_and_auto_fallback(vault, stub_server, monkeypatch):
    from brain import ask, settings
    settings.save({"ai_provider": "auto", "ollama_url": stub_server, "ollama_model": "llama-test"})
    assert ask.active_provider() == "ollama"           # no Claude key, Ollama reachable
    _Stub.reply = {"message": {"content": "Mobile ions screen it [1][2]."}}
    r = ask.ask("Debye length?")
    assert _Stub.requests[-1]["path"] == "/api/chat" and _Stub.requests[-1]["body"]["model"] == "llama-test"
    assert r["answer"].startswith("Mobile ions")
    settings.save({"ollama_url": "http://127.0.0.1:9"})  # nothing listening
    assert ask.active_provider() == "off"


def test_api_errors_are_reported_not_raised(vault, monkeypatch):
    from brain import ask, settings
    settings.save({"ai_provider": "anthropic", "anthropic_api_key": "sk-ant-test"})
    monkeypatch.setattr(ask, "ANTHROPIC_URL", "http://127.0.0.1:9/v1/messages")
    r = ask.ask("Debye length?")
    assert r["error"] and r["sources"]
