"""usage: GTA=<game folder> python stream_files.py <app folder> OUT.json     names of all streamed files, by archive. Only reads, 5 seconds.

The game has a fixed number of places for each kind (pools.py). Which archives story mode opens, and in which order, is in OpenIV.log:
count the distinct names up to its last line to see which table was full. That is how the crash of the 8.4 km map was found.
"""
import collections
import json
import os
import pathlib
import struct
import sys

sys.path.insert(0, sys.argv[1])
from fivefury.crypto import ensure_game_crypto  # noqa: E402

GAME, KINDS = pathlib.Path(os.environ["GTA"]), set("ydr ydd yft ytd ytyp ybn ymap ynv ynd ycd".split())
OPEN, FOLDER = 0x4E45504F, 0x7FFFFF00
crypto, found, errors = ensure_game_crypto(), collections.defaultdict(list), []


def walk(f, base, size, name, where, depth=0):
    f.seek(base)
    magic, n, length, enc = struct.unpack("<4s3I", f.read(16))
    if magic != b"7FPR":
        raise ValueError("no archive")
    shift = length >> 28 & 7
    toc, names = f.read(n * 16), f.read(length & 0xFFFFFFF)
    if enc not in (0, OPEN):
        toc, names = (crypto.decrypt_archive_table(b, enc, archive_name=name, archive_size=size) for b in (toc, names))
    for i in range(n):
        low, plain, _ = struct.unpack_from("<QII", toc, i * 16)
        if low >> 32 == FOLDER:
            continue
        start = (low & 0xFFFF) << shift
        file = names[start:names.index(b"\0", start)].decode("latin1").lower()
        kind = file.rsplit(".", 1)[-1]
        if kind == "rpf" and depth < 4 and not any(k in file for k in ("sfx", "movie", "audio")):
            try:
                walk(f, base + (low >> 40 & 0x7FFFFF) * 512, low >> 16 & 0xFFFFFF or plain, file, f"{where}/{file}", depth + 1)
            except Exception as x:
                errors.append(f"{where}/{file}: {x!r}"[:200])
        elif kind in KINDS:
            found[where].append(file)


for path in [*sorted(GAME.glob("x64*.rpf")), *sorted(GAME.glob("update/*.rpf")), *sorted(GAME.glob("update/x64/dlcpacks/*/dlc*.rpf"))]:
    try:
        with open(path, "rb") as f:
            walk(f, 0, path.stat().st_size, path.name, path.relative_to(GAME).as_posix())
    except Exception as x:
        errors.append(f"{path.name}: {x!r}"[:200])
pathlib.Path(sys.argv[2]).write_text(json.dumps({"files": found, "errors": errors}))
print({k: len({n for v in found.values() for n in v if n.endswith("." + k)}) for k in sorted(KINDS)}, len(errors), "errors")
