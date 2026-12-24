"""Starts the app: python -m rw2gta.app"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

from .. import __version__
from .server import PORT, serve

CLOSED_AFTER = 150                 # seconds without a sign of life


def edge() -> Path | None:
    """Microsoft Edge is part of Windows and can show a page in a window of its own."""
    for root in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        exe = Path(os.environ.get(root, "")) / "Microsoft/Edge/Application/msedge.exe"
        if exe.is_file():
            return exe
    return None


def already_open(note: Path) -> tuple[str, str] | None:
    """Address and version of an app that is running already."""
    try:
        url = note.read_text()
        with urllib.request.urlopen(url + "api/state", timeout=3) as state:
            return url, json.load(state)["version"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def show(exe: Path, url: str, data: Path) -> None:
    subprocess.run([str(exe), f"--app={url}", f"--user-data-dir={data / 'window'}", "--window-size=1440,900",
                    "--no-first-run", "--no-default-browser-check", "--disable-sync"])


def run(data: Path) -> None:
    note, exe = data / "address.txt", edge() if sys.platform == "win32" else None
    other = already_open(note) if exe else None
    if other and other[1] == __version__:
        return show(exe, other[0], data)
    # An older version that is still open keeps its port: Windows would let two programs share it.
    app, server = serve(data, 0 if other else int(os.environ.get("RW2GTA_PORT", PORT)))
    url = f"http://127.0.0.1:{server.server_port}/"
    note.write_text(url)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "serving", url, "window:", exe or "default browser", flush=True)
    if exe:
        show(exe, url, data)
        print(time.strftime("%H:%M:%S"), "Edge handed over or closed", flush=True)
    elif not os.environ.get("RW2GTA_NO_WINDOW"):
        webbrowser.open(url)
    # Edge may pass the window on to another process and end at once, so the page itself tells whether it is open.
    # It asks for news all the time, at least once a minute while it is in the background.
    while not exe or time.time() - app.seen < CLOSED_AFTER or app.job.get("kind") not in (None, "generate") and app.busy():
        time.sleep(1)
    app.cancel()


def writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / f"probe{os.getpid()}"
        probe.mkdir()
        probe.rmdir()
        return True
    except OSError:
        return False


def data_folder() -> Path:
    """Where maps and downloads go. Windows gives programs that start from some folders no right to write to the user's
    own data folder (a folder that is shared with Claude is one of them); then everything stays beside the app."""
    if os.environ.get("RW2GTA_DATA"):
        return Path(os.environ["RW2GTA_DATA"])
    usual = Path(os.environ.get("LocalAppData") or Path.home()) / "RealWorld2GTA"
    beside = Path(__file__).resolve().parents[2] / "data"
    return usual if writable(usual) or not writable(beside) else beside


def main() -> None:
    data = data_folder()
    data.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":                              # pythonw has no console: keep what it says in a file
        sys.stdout = sys.stderr = open(data / "app.log", "a", encoding="utf-8", buffering=1)
    try:
        run(data)
    except Exception as e:
        traceback.print_exc()
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"The app could not start.\n\n{type(e).__name__}: {e}\n\nDetails: {data / 'app.log'}", "RealWorld2GTA", 16)


if __name__ == "__main__":
    main()
