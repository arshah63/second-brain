"""Ask your notes: answers written only from your own notes and PDFs, with citations.

Retrieval is always local (passage embeddings + keyword search). The answer
is written by whichever model is configured in Settings:

- Claude (Anthropic API): best answers; the retrieved passages and your
  question are sent to Anthropic.
- Ollama: a model running on your own computer; nothing leaves the machine.
- Off / unavailable: no written answer, just the most relevant passages.
"""
import json
import re
import urllib.error
import urllib.request

import markdown

from brain import db, search, settings
from brain.sanitize import clean_html

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
TIMEOUT = 90
MAX_SOURCE_CHARS = 1200

SYSTEM_PROMPT = (
    "You answer questions for a student using only the excerpts from their own notes and PDFs "
    "provided below. Rules:\n"
    "- Use only the excerpts. Do not add facts from general knowledge.\n"
    "- Cite every claim with the excerpt number in square brackets, like [2] or [1][3].\n"
    "- If the excerpts don't contain the answer, say so plainly and mention what they do cover.\n"
    "- Be concise: a short paragraph or a few bullet points. Use LaTeX only if the excerpts do."
)


class AskError(Exception):
    pass


def _http_json(url: str, payload: dict, headers: dict, timeout: int = TIMEOUT) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"content-type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        try:
            detail = json.loads(detail).get("error", {}).get("message", detail)
        except (ValueError, AttributeError):
            pass
        raise AskError(f"{e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AskError(f"Could not connect: {getattr(e, 'reason', e)}") from e


def ollama_available(url: str | None = None) -> bool:
    url = (url or settings.load()["ollama_url"]).rstrip("/")
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def active_provider() -> str:
    """Which model will actually answer: 'anthropic', 'ollama' or 'off'."""
    cfg = settings.load()
    choice = cfg["ai_provider"]
    if choice == "anthropic":
        return "anthropic" if settings.anthropic_key() else "off"
    if choice in ("ollama", "off"):
        return choice
    if settings.anthropic_key():
        return "anthropic"
    return "ollama" if ollama_available(cfg["ollama_url"]) else "off"


def complete(system: str, user: str, provider: str | None = None, max_tokens: int = 1024) -> str:
    """One completion from the configured model."""
    cfg = settings.load()
    provider = provider or active_provider()
    if provider == "anthropic":
        data = _http_json(ANTHROPIC_URL, {
            "model": cfg["anthropic_model"],
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }, {"x-api-key": settings.anthropic_key(), "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    if provider == "ollama":
        data = _http_json(cfg["ollama_url"].rstrip("/") + "/api/chat", {
            "model": cfg["ollama_model"],
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }, {})
        return (data.get("message", {}) or {}).get("content", "").strip()
    raise AskError("No AI model is set up")


def _source_label(meta: dict, page) -> str:
    return f"{meta['title']} (PDF, page {page})" if page else meta["title"]


def build_sources(passages: list[dict]) -> list[dict]:
    metas = db.metas_for([p["path"] for p in passages])
    sources = []
    for p in passages:
        meta = metas.get(p["path"])
        if not meta:
            continue
        sources.append({
            "n": len(sources) + 1, "path": p["path"], "title": meta["title"], "kind": meta["kind"],
            "page": p.get("page"), "text": p["text"], "label": _source_label(meta, p.get("page")),
        })
    return sources


def build_prompt(question: str, sources: list[dict]) -> str:
    parts = []
    for s in sources:
        text = s["text"] if len(s["text"]) <= MAX_SOURCE_CHARS else s["text"][:MAX_SOURCE_CHARS] + "…"
        parts.append(f"[{s['n']}] {s['label']}\n{text}")
    return "Excerpts:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


_CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def render_answer(text: str, sources: list[dict], url_for_source) -> str:
    """Model text → safe HTML with [n] turned into links to the cited note/page."""
    html = clean_html(markdown.markdown(text or "", extensions=["sane_lists"]))
    by_n = {s["n"]: s for s in sources}

    def link(m):
        out = []
        for num in re.split(r"\s*,\s*", m.group(1)):
            s = by_n.get(int(num))
            if s:
                title = s["label"].replace('"', "&quot;")
                out.append(f'<a class="cite" href="{url_for_source(s)}" title="{title}">[{num}]</a>')
            else:
                out.append(f"[{num}]")
        return "".join(out)

    parts = re.split(r"(<[^>]+>)", html)
    for i, part in enumerate(parts):
        if part and not part.startswith("<"):
            parts[i] = _CITE_RE.sub(link, part)
    return "".join(parts)


def ask(question: str, scope_path: str | None = None, k: int = 8) -> dict:
    """{question, provider, answer (raw text or None), sources, error}"""
    question = (question or "").strip()
    result = {"question": question, "provider": "off", "answer": None, "sources": [], "error": None}
    if not question:
        return result
    sources = build_sources(search.retrieve(question, k=k, scope_path=scope_path))
    result["sources"] = sources
    provider = active_provider()
    result["provider"] = provider
    if provider == "off" or not sources:
        return result
    try:
        result["answer"] = complete(SYSTEM_PROMPT, build_prompt(question, sources), provider)
    except AskError as e:
        result["error"] = str(e)
    return result
