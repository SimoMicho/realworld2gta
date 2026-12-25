"""usage: GTA=<game folder> python map_files.py <app folder> OUT.json     which files make up Los Santos? Only reads.

For hiding Los Santos below a large map: every .ymap, .ybn, .ynv, .ynd, .ymt and _manifest.ymf, in which archive, how large it is.
Run it in the background, it opens every archive of the game.
"""
import collections
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, sys.argv[1])
from fivefury.crypto import ensure_game_crypto  # noqa: E402
from fivefury.rpf.archive import RpfArchive  # noqa: E402

GAME, WANTED = pathlib.Path(os.environ["GTA"]), (".ymap", ".ybn", ".ynv", ".ynd", ".ymt", "_manifest.ymf", "water.xml", "heightmap.dat", "waterheight.dat")
SKIP = ("ped", "vehic", "weap", "cloth", "cuts", "anim", "audio", "sfx", "movie", "script")
crypto, start, found, errors = ensure_game_crypto(), time.time(), collections.defaultdict(list), []


def walk(archive, where, depth=0):
    for e in list(archive.iter_entries()):
        name = e.name.lower()
        if name.endswith(".rpf"):
            if depth < 4 and ("/levels/" in f"/{e.path.lower()}" or "/levels/" in where.lower() or not any(k in name for k in SKIP)):      # sanpedro is no "ped"
                try:
                    walk(archive.load_nested_archive(e), f"{where}/{e.path}", depth + 1)
                except Exception as x:
                    errors.append(f"{where}/{name}: {x!r}"[:200])
        elif name.endswith(WANTED):
            found[where].append([e.path, getattr(e, "file_size", 0)])


archives = [*sorted(GAME.glob("x64*.rpf")), GAME / "common.rpf", GAME / "update/update.rpf", *sorted(GAME.glob("update/x64/dlcpacks/*/dlc.rpf"))]
for path in archives:
    if path.exists():
        try:
            walk(RpfArchive.from_path(path, crypto=crypto), str(path.relative_to(GAME)).replace("\\", "/"))
        except Exception as x:
            errors.append(f"{path.name}: {x!r}"[:200])
        print(round(time.time() - start), path.name, sum(map(len, found.values())), flush=True)
pathlib.Path(sys.argv[2]).write_text(json.dumps({"files": found, "errors": errors}))
print({end: sum(n.lower().endswith(end) for v in found.values() for n, _ in v) for end in WANTED}, len(errors), "errors")
