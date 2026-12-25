"""Local web server behind the app window. Listens on this PC only."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import __version__, game

WEB = Path(__file__).parent / "web"
AGENT = f"RealWorld2GTA/{__version__} (desktop map generator)"
GEOCODER = "https://nominatim.openstreetmap.org"
STEPS = ["Starting", "Downloading segment data", "Downloading building data", "Downloading water data",
         "Downloading land use data", "Downloading land data", "Downloading infrastructure data", "Downloading elevation",
         "Building ground", "Designing buildings", "Building houses and shops", "Simplifying distant buildings",
         "Planting trees and street furniture", "Building traffic paths", "Building navigation mesh",
         "Writing the preview", "Writing models", "Writing collision", "Packing dlc.rpf", "Done"]
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class App:
    def __init__(self, data: Path):
        self.maps, self.cache, self.settings_file = data / "maps", data / "cache", data / "settings.json"
        for d in (self.maps, self.cache):
            d.mkdir(parents=True, exist_ok=True)
        for left in self.maps.glob(".*"):       # a run that was broken off
            shutil.rmtree(left, ignore_errors=True)
        self.token, self.lock = secrets.token_urlsafe(24), threading.Lock()
        self.job: dict = {}             # state shown in the window
        self.process: subprocess.Popen | None = None
        self.asked, self.answers = 0.0, {}
        self.seen = time.time()         # last sign of life of the window
        try:
            self.settings = json.loads(self.settings_file.read_text("utf-8"))
        except (OSError, ValueError):
            self.settings = {}

    # ------------------------------------------------------------ places

    def geocode(self, path: str, **query):
        """Nominatim asks for at most one request a second, an own agent name and cached answers."""
        url = f"{GEOCODER}/{path}?" + urllib.parse.urlencode({**query, "format": "jsonv2", "accept-language": "en"})
        with self.lock:
            if url not in self.answers:
                time.sleep(max(0.0, self.asked + 1.1 - time.time()))
                self.asked = time.time()
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=15) as r:
                    self.answers[url] = json.load(r)
            return self.answers[url]

    def search(self, text: str) -> list[dict]:
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*", text)
        if m and abs(float(m[1])) <= 85 and abs(float(m[2])) <= 180:
            return [{"name": f"{float(m[1]):.5f}, {float(m[2]):.5f}", "lat": float(m[1]), "lon": float(m[2])}]
        return [{"name": r["display_name"], "lat": float(r["lat"]), "lon": float(r["lon"])}
                for r in self.geocode("search", q=text, limit=6)]

    def name_of(self, lat: float, lon: float) -> str:
        try:
            a = self.geocode("reverse", lat=lat, lon=lon, zoom=14).get("address", {})
            near = next((a[k] for k in ("neighbourhood", "suburb", "quarter", "village", "town", "city") if a.get(k)), "")
            town = next((a[k] for k in ("city", "town", "village", "municipality", "county", "state") if a.get(k)), "")
            return ", ".join(dict.fromkeys(x for x in (near, town, a.get("country", "")) if x)) or f"{lat:.4f}, {lon:.4f}"
        except (OSError, ValueError):
            return f"{lat:.4f}, {lon:.4f}"

    # ------------------------------------------------------------ maps

    def folder(self, key: str) -> Path:
        if not re.fullmatch(r"[\w-]+", key) or not (self.maps / key / "map.json").exists():
            raise ValueError("This map no longer exists.")
        return self.maps / key

    def list(self) -> list[dict]:
        out = []
        for f in self.maps.glob("[!.]*/map.json"):
            try:
                out.append({**json.loads(f.read_text("utf-8")), "id": f.parent.name})
            except ValueError:
                continue
        return sorted(out, key=lambda m: m["id"], reverse=True)

    def busy(self) -> bool:
        return self.job.get("state") == "running"

    def begin(self, kind: str, **more) -> None:
        with self.lock:
            if self.busy():
                raise ValueError("Something is still running. Wait for it or cancel it first.")
            self.job = {"kind": kind, "state": "running", "step": "Starting", "fraction": 0.0, "started": time.time(), **more}

    def generate(self, lat: float, lon: float, size: float, quality: str, place: str = "", rooms: bool = True, winter: bool = False) -> None:
        from .. import blocks
        from ..world import QUALITY
        lat, lon, size = float(lat), float(lon), float(size)
        if not (abs(lat) <= 80 and abs(lon) <= 180 and 400 <= size <= blocks.LARGEST and quality in QUALITY):
            raise ValueError(f"Pick a place between 80° south and 80° north and a size from 400 m to {blocks.LARGEST / 1000:.1f} km.")
        self.begin("generate", place=place)
        threading.Thread(target=self._generate, args=(lat, lon, size, quality, place, bool(rooms), bool(winter)), daemon=True).start()

    def _generate(self, lat, lon, size, quality, place, rooms, winter) -> None:
        job, key = self.job, time.strftime("%Y%m%d-%H%M%S")
        part, log = self.maps / f".{key}", self.maps.parent / "last-run.log"
        try:
            job["place"] = place = place or self.name_of(lat, lon)
            settings = {"lat": lat, "lon": lon, "size": size, "quality": quality, "place": place, "rooms": rooms, "winter": winter,
                        "cache": str(self.cache), "out": str(part)}
            with open(log, "w", encoding="utf-8") as err:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "rw2gta.app.job"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                    encoding="utf-8", creationflags=FLAGS, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    cwd=Path(__file__).resolve().parents[2])
                self.process.stdin.write(json.dumps(settings) + "\n")
                self.process.stdin.close()
                for line in self.process.stdout:
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if "step" in message:
                        job["step"] = message["step"]
                        if message["step"] in STEPS:
                            job["fraction"] = STEPS.index(message["step"]) / (len(STEPS) - 1)
                    if "share" in message:                  # blocks of a large map, most of the work
                        job["fraction"] = 0.15 + 0.7 * message["share"]
                    job.update({k: message[k] for k in ("error", "done") if k in message})
                self.process.wait()
            if job["state"] == "cancelled":
                return
            if "done" not in job:
                raise RuntimeError(job.pop("error", None) or f"Generation stopped unexpectedly. Details: {log}")
            shutil.rmtree(part / "stream", ignore_errors=True)      # loose copies of what is inside the pack
            part.rename(self.maps / key)
            job.update(state="done", map=key, seconds=round(time.time() - job["started"]))
        except Exception as e:
            job.update(state="failed", error=str(e))
        finally:
            self.process = None
            if part.exists():
                shutil.rmtree(part, ignore_errors=True)

    def cancel(self) -> None:
        if self.process and self.busy():
            self.job["state"] = "cancelled"
            self.process.kill()

    def delete(self, id: str) -> None:
        shutil.rmtree(self.folder(id))

    # ------------------------------------------------------------ game

    def game(self) -> Path | None:
        chosen = self.settings.get("game")
        return Path(chosen) if game.is_game(chosen) else game.find_game() if sys.platform == "win32" else None

    def set_game(self, folder: str) -> None:
        folder = folder.strip().strip('"')
        if not game.is_game(folder):
            raise ValueError("GTA5.exe was not found in this folder.")
        self.settings["game"] = folder
        self.settings_file.write_text(json.dumps(self.settings), "utf-8")

    def install(self, id: str) -> None:
        folder, where = self.folder(id), self.game()
        if not where:
            raise ValueError("GTA V Legacy was not found. Set its folder first.")
        missing = game.status(where)["missing"]
        if missing:
            raise ValueError("Missing in the game folder: " + ", ".join(m["file"] for m in missing))
        info = json.loads((folder / "map.json").read_text("utf-8"))
        self.begin("install", place=info["place"])
        job = self.job

        def run():
            try:
                game.install(where, folder / info["pack"], info, lambda s, f: job.update(step=s, fraction=f))
                self.settings["installed"] = id
                self.settings_file.write_text(json.dumps(self.settings), "utf-8")
                job.update(state="done", map=id)
            except PermissionError as e:
                job.update(state="failed", error=f"Windows does not let the app write to the game folder ({e.filename}). Copy the whole app folder "
                                                 "to another place, for example the desktop, and start RealWorld2GTA.exe from there.")
            except Exception as e:
                job.update(state="failed", error=str(e))
        threading.Thread(target=run, daemon=True).start()

    def uninstall(self) -> None:
        where = self.game()
        if where and not self.busy():
            game.uninstall(where)

    def state(self) -> dict:
        where, info = self.game(), None
        if where:
            try:
                info = {"folder": str(where), **game.status(where)}
            except (OSError, ValueError, KeyError) as e:
                info = {"folder": str(where), "missing": [], "installed": False, "outdated": False, "problem": str(e)}
        return {"version": __version__, "game": info, "maps": self.list(), "job": self.job,
                "installed": self.settings.get("installed") if info and info["installed"] else None}


POSTS = {"generate", "cancel", "delete", "set_game", "install", "uninstall"}


def handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, body: bytes, kind="application/json", code=200):
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def answer(self, work):
            """Other web pages open in a browser must not be able to use this server."""
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                return self.reply(b'{"error":"wrong host"}', code=403)
            app.seen = time.time()
            try:
                work()
            except (ConnectionError, TimeoutError):
                pass
            except Exception as e:
                self.reply(json.dumps({"error": str(e) or type(e).__name__}).encode(), code=400)

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            self.answer(lambda: self.get(url.path, dict(urllib.parse.parse_qsl(url.query))))

        def get(self, path, query):
            if path == "/":
                page = (WEB / "index.html").read_text("utf-8").replace("%TOKEN%", app.token)
                return self.reply(page.encode(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self.reply(json.dumps(app.state()).encode())
            if path == "/api/job":
                return self.reply(json.dumps(app.job).encode())
            if path == "/api/search":
                return self.reply(json.dumps(app.search(query.get("q", ""))).encode())
            m = re.fullmatch(r"/maps/([\w-]+)/([\w.-]+)", path)
            file = app.folder(m[1]) / "preview" / m[2] if m else WEB / path.lstrip("/")
            root = app.maps if m else WEB
            if not file.resolve().is_relative_to(root.resolve()) or not file.is_file():
                return self.reply(b"{}", code=404)
            self.reply(file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")

        def do_POST(self):
            self.answer(self.post)

        def post(self):
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 65536))
            name = self.path.removeprefix("/api/")
            if not secrets.compare_digest(self.headers.get("X-Token", ""), app.token) or name not in POSTS:
                return self.reply(b'{"error":"not allowed"}', code=403)
            getattr(app, name)(**json.loads(body or b"{}"))
            self.reply(b"{}")
    return Handler


PORT = 47815


def serve(data: Path, port: int = 0) -> tuple[App, ThreadingHTTPServer]:
    for ext, kind in ((".js", "text/javascript"), (".css", "text/css"), (".png", "image/png")):
        mimetypes.add_type(kind, ext)       # the Windows registry sometimes says otherwise
    app = App(data)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    except OSError:                         # taken by another program
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return app, server
