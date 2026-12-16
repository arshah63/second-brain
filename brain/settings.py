"""User settings, stored in ~/second-brain-data/settings.json (owner-only permissions)."""
import json
import os

from brain.storage import _data_dir

DEFAULTS = {
    # "auto" = Claude if an API key is set, else Ollama if it's running, else
    # show the best passages without a written answer.
    "ai_provider": "auto",
    "anthropic_api_key": "",
    "anthropic_model": "claude-sonnet-5-5",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "llama3.1:8b",
}
PROVIDERS = ("auto", "anthropic", "ollama", "off")


def _path():
    return _data_dir() / "settings.json"


def load() -> dict:
    data = dict(DEFAULTS)
    try:
        stored = json.loads(_path().read_text(encoding="utf-8"))
        data.update({k: v for k, v in stored.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    if data["ai_provider"] not in PROVIDERS:
        data["ai_provider"] = "auto"
    return data


def save(updates: dict) -> dict:
    data = load()
    data.update({k: v for k, v in updates.items() if k in DEFAULTS})
    path = _path()
    # Created owner-only (0600) because it can hold an API key.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.chmod(path, 0o600)
    return data


def anthropic_key() -> str:
    """Environment variable wins over the stored key."""
    return os.environ.get("ANTHROPIC_API_KEY") or load().get("anthropic_api_key", "")


def masked_key() -> str:
    key = anthropic_key()
    if not key:
        return ""
    return key[:7] + "…" + key[-4:] if len(key) > 14 else "set"


def key_from_env() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
