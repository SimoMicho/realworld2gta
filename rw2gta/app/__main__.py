"""Starts the app: python -m rw2gta.app"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from .server import PORT, serve


def edge() -> Path | None:
    """Microsoft Edge is part of Windows and can show a page in a window of its own."""
    for root in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        exe = Path(os.environ.get(root, "")) / "Microsoft/Edge/Application/msedge.exe"
        if exe.is_file():
            return exe
    return None


def already_open(note: Path) -> str | None:
    """Address of an app that is running already."""
    try:
        url = note.read_text()
        with urllib.request.urlopen(url, timeout=1) as page:
            return url if b"RealWorld2GTA" in page.read() else None
    except (OSError, ValueError):
        return None


def show(exe: Path, url: str, data: Path) -> None:
    subprocess.run([str(exe), f"--app={url}", f"--user-data-dir={data / 'window'}", "--window-size=1440,900",
                    "--no-first-run", "--no-default-browser-check", "--disable-sync"])


def main() -> None:
    data = Path(os.environ.get("RW2GTA_DATA") or Path(os.environ.get("LocalAppData") or Path.home()) / "RealWorld2GTA")
    data.mkdir(parents=True, exist_ok=True)
    note, exe = data / "address.txt", edge() if sys.platform == "win32" else None
    if exe and (url := already_open(note)):
        return show(exe, url, data)
    app, server = serve(data, int(os.environ.get("RW2GTA_PORT", PORT)))
    url = f"http://127.0.0.1:{server.server_port}/"
    note.write_text(url)
    if exe:
        show(exe, url, data)
        while app.busy():               # a closed window does not break off an installation
            if app.job["kind"] == "generate":
                app.cancel()
            time.sleep(0.2)
    else:
        if not os.environ.get("RW2GTA_NO_WINDOW"):
            webbrowser.open(url)
        print(url, flush=True)
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
