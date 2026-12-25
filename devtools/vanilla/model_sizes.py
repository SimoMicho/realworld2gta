"""usage: model_sizes.py ARCHIVE NAME...    in which type files of an archive models are declared, with draw distance and bounding box.

Set GTA to the game's folder. Models whose type file also holds proc_grasses01 are always loaded and work in grass batches.
"""
import os, pathlib, struct, sys, zlib
from fivefury import jenk_hash
from fivefury.crypto import ensure_game_crypto
from fivefury.rpf.archive import RpfArchive

names = {struct.pack("<I", jenk_hash(n) & 0xffffffff): n for n in sys.argv[2:]}


def raw(b):
    b = bytes(b)
    try:
        return zlib.decompress(b[16:] if b[:4] == b"RSC7" else b, -15)
    except zlib.error:
        return b


def walk(archive, path, depth=0):
    for e in list(archive.iter_entries()):
        n = e.name.lower()
        try:
            if n.endswith(".rpf") and depth < 3 and not any(k in n for k in ("ped", "vehic", "weap", "cloth", "cuts", "anim", "audio")):
                walk(archive.load_nested_archive(e), path + "/" + n, depth + 1)
            elif n.endswith(".ytyp"):
                r = raw(archive.read_entry_standalone(e))
                for h, name in names.items():
                    at = r.find(h, 88)
                    while at >= 0:                          # the name lies 88 bytes into an archetype
                        lod, lo, hi = struct.unpack_from("<f", r, at - 80)[0], struct.unpack_from("<3f", r, at - 56), struct.unpack_from("<3f", r, at - 40)
                        if 1 <= lod <= 5000 and all(-200 < a <= b < 200 for a, b in zip(lo, hi)):
                            print(name, f"{path}/{n}", f"lod {lod:.0f}", "size", *(f"{b - a:.2f}" for a, b in zip(lo, hi)), f"foot {lo[2]:.2f}", flush=True)
                            break
                        at = r.find(h, at + 4)
        except Exception as x:
            print("error", path, n, repr(x)[:80], flush=True)


walk(RpfArchive.from_path(pathlib.Path(os.environ["GTA"]) / sys.argv[1], crypto=ensure_game_crypto()), sys.argv[1])
print("done")
