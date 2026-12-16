"""Open Second Brain like an app (macOS): no Terminal needed.

`brain install-app` sets up two things:
- a login service (launchd agent) that keeps `brain serve` running in the
  background and restarts it if it stops;
- "Second Brain.app" in ~/Applications, which opens the app in its own
  window (Chrome/Edge/Brave "app mode" when installed, otherwise your
  default browser). Put it in the Dock like any other app.

`brain uninstall-app` removes both. Your notes are never touched.
"""
import os
import plistlib
import shutil
import stat
import subprocess
import sys
from pathlib import Path

LABEL = "com.secondbrain.server"
APP_NAME = "Second Brain.app"


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home())


def agent_path() -> Path:
    return _home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def app_path() -> Path:
    return _home() / "Applications" / APP_NAME


def agent_plist(port: int, python: str | None = None) -> dict:
    python = python or sys.executable
    logs = _home() / "second-brain-data" / "logs"
    env = {"PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"}
    for key in ("BRAIN_DATA_DIR", "ANTHROPIC_API_KEY", "HF_HOME"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return {
        "Label": LABEL,
        # `python -m brain.cli` works wherever the package is installed (venv or not).
        "ProgramArguments": [python, "-m", "brain.cli", "serve", "--no-browser", "--port", str(port)],
        "RunAtLoad": True,
        "KeepAlive": True,
        "WorkingDirectory": str(_home()),
        "EnvironmentVariables": env,
        "StandardOutPath": str(logs / "server.log"),
        "StandardErrorPath": str(logs / "server.log"),
    }


def launcher_script(port: int) -> str:
    url = f"http://127.0.0.1:{port}"
    return f"""#!/bin/bash
# Second Brain launcher: make sure the server is up, then open it in its own window.
URL="{url}"
if ! curl -s -o /dev/null --max-time 1 "$URL"; then
  launchctl kickstart "gui/$(id -u)/{LABEL}" >/dev/null 2>&1
  for i in $(seq 1 40); do
    curl -s -o /dev/null --max-time 1 "$URL" && break
    sleep 0.5
  done
fi
for browser in "Google Chrome" "Microsoft Edge" "Brave Browser" "Chromium"; do
  if [ -d "/Applications/$browser.app" ] || [ -d "$HOME/Applications/$browser.app" ]; then
    open -na "$browser" --args --app="$URL" --new-window
    exit 0
  fi
done
open "$URL"
"""


def info_plist() -> dict:
    return {
        "CFBundleName": "Second Brain",
        "CFBundleDisplayName": "Second Brain",
        "CFBundleIdentifier": "com.secondbrain.launcher",
        "CFBundleVersion": "1.0",
        "CFBundleShortVersionString": "1.0",
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "second-brain",
        "LSUIElement": False,
    }


def install(port: int = 5050, load: bool = True) -> dict:
    """Create the login service and the app. Returns the paths written."""
    if sys.platform != "darwin" and load:
        raise RuntimeError("install-app is for macOS. On other systems, run `brain serve`.")
    (_home() / "second-brain-data" / "logs").mkdir(parents=True, exist_ok=True)

    plist = agent_path()
    plist.parent.mkdir(parents=True, exist_ok=True)
    if load and plist.exists():
        subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(plist)], capture_output=True)
    with open(plist, "wb") as f:
        plistlib.dump(agent_plist(port), f)

    app = app_path()
    if app.exists():
        shutil.rmtree(app)
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(info_plist(), f)
    exe = macos / "second-brain"
    exe.write_text(launcher_script(port), encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if load:
        subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist)], capture_output=True)
    return {"agent": str(plist), "app": str(app)}


def uninstall(unload: bool = True) -> list[str]:
    removed = []
    plist = agent_path()
    if plist.exists():
        if unload and sys.platform == "darwin":
            subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(plist)], capture_output=True)
        plist.unlink()
        removed.append(str(plist))
    app = app_path()
    if app.exists():
        shutil.rmtree(app)
        removed.append(str(app))
    return removed
