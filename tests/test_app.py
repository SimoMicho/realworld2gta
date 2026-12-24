"""Installer and app server, without the game: python tests/test_app.py"""
import json
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import game  # noqa: E402
from rw2gta.app.server import serve  # noqa: E402
from rw2gta.rpfedit import OPEN, Rpf  # noqa: E402

XML = ("<SMandatoryPacksData>\r\n\t<Paths>\r\n\t\t<Item>dlcpacks:/patch2026_01/</Item>\r\n\t</Paths>\r\n"
       "</SMandatoryPacksData>").encode()


def archive(path: Path) -> None:
    """/common/data/{dlclist.xml, other.txt}"""
    names, at = b"\0", {"": 0}
    for n in ("common", "data", "dlclist.xml", "other.txt"):
        at[n] = len(names)
        names += n.encode() + b"\0"
    names += bytes(-len(names) % 16)
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = z.compress(XML) + z.flush()
    folder = lambda n, first, count: struct.pack("<4I", at[n], 0x7FFFFF00, first, count)
    file = lambda n, stored, sector, size: struct.pack("<QII", at[n] | stored << 16 | sector << 40, size, 0)
    toc = folder("", 1, 1) + folder("common", 2, 1) + folder("data", 3, 2)
    toc += file("dlclist.xml", len(packed), 1, len(XML)) + file("other.txt", 0, 2, 5)
    path.parent.mkdir(parents=True)
    path.write_bytes((struct.pack("<4s3I", b"7FPR", 5, len(names), OPEN) + toc + names).ljust(512, b"\0")
                     + packed.ljust(512, b"\0") + b"hello".ljust(512, b"\0"))


def test_install_and_remove(tmp):
    root = tmp / "gta"
    archive(root / "update/update.rpf")
    original = (root / "update/update.rpf").read_bytes()
    (root / "GTA5.exe").write_bytes(b"")
    pack = tmp / "dlc.rpf"
    pack.write_bytes(b"map one")
    game.running = lambda: False
    assert game.is_game(root) and [m["file"] for m in game.status(root)["missing"]] == list(game.NEEDS)
    for content in (b"map one", b"map two"):            # the second installation replaces the first
        pack.write_bytes(content)
        game.install(root, pack, {"spawn": (1.0, -2.5, 3.0), "place": "Zürich"})
        rpf = Rpf(root / "mods/update/update.rpf")
        text = rpf.read(game.DLCLIST).decode()
        assert text.count(game.ITEM) == 1 and text.index("patch2026") < text.index(game.ITEM) < text.index("</Paths>")
        assert rpf.read("common/data/other.txt") == b"hello"
        assert (root / "mods/update/x64/dlcpacks/rw2gta/dlc.rpf").read_bytes() == content
        assert game.status(root)["installed"] and (root / "rw2gta.txt").read_text().startswith("1.000 -2.500 3.000")
    game.uninstall(root)
    assert Rpf(root / "mods/update/update.rpf").read(game.DLCLIST) == XML and not game.status(root)["installed"]
    assert not (root / "rw2gta.asi").exists() and (root / "update/update.rpf").read_bytes() == original


def test_server(tmp):
    app, server = serve(tmp / "data")
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, body=None, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, body, headers), timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    key = {"X-Token": app.token}
    assert app.token.encode() in call("/")[1]
    assert call("/api/state", Host="evil.example")[0] == 403
    assert call("/api/cancel", b"{}")[0] == 403 and call("/api/cancel", b"{}", **key)[0] == 200
    assert call("/api/serve", b"{}", **key)[0] == 403
    assert call("/../server.py")[0] == 404 and call("/maps/x/scene.json")[0] == 400
    assert json.loads(call("/api/search?q=46.18,-123.8")[1])[0]["lat"] == 46.18
    bad = json.dumps({"lat": 1, "lon": 2, "size": 99999, "quality": "high"}).encode()
    assert call("/api/generate", bad, **key)[0] == 400
    server.shutdown()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            with tempfile.TemporaryDirectory() as t:
                test(Path(t))
            print(f"ok {name} {time.time() - start:.1f}s")
