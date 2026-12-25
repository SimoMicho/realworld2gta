"""usage: python tools/index_santos.py MAP_FILES.json     writes rw2gta/assets/index/santos.txt.xz

MAP_FILES.json is the list `devtools/vanilla/map_files.py` makes from an installed game. Only names are kept: of the placements, collision,
walking mesh and paths of Los Santos in story mode. Left out are the packs of GTA Online, whose files story mode does not load
(they would be new names, which cost room in the game's tables), North Yankton and the collision of rooms, which is loaded only with a room.
"""
import json
import lzma
import re
import sys
from pathlib import Path

names = set()
for archive, files in json.load(open(sys.argv[1]))["files"].items():
    where = archive.lower()
    if re.search(r"/dlcpacks/mp|dlc_patch/mp|_prologue", where):
        continue
    for path, _ in files:
        n = path.lower().rsplit("/", 1)[-1]
        if "/v_int_" in where and "metro" not in where and n.endswith(".ybn"):
            continue
        if n.startswith("prologue") or n.startswith("nodes") and int(n[5:-4]) > 1023:    # GTA Online's island has numbers outside the grid
            continue
        if n.endswith((".ymap", ".ybn")) or re.fullmatch(r"navmesh\[\d+\]\[\d+\]\.ynv|nodes\d+\.ynd", n):
            names.add(n)
out = Path(__file__).resolve().parents[1] / "rw2gta/assets/index/santos.txt.xz"
out.write_bytes(lzma.compress("\n".join(sorted(names)).encode("ascii"), preset=9))
print({e: sum(n.endswith(e) for n in names) for e in (".ymap", ".ybn", ".ynv", ".ynd")}, out.stat().st_size, "bytes")
