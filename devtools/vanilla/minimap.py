
import json, pathlib, traceback, re, struct
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
import fivefury
G = pathlib.Path(__import__("os").environ["GTA"])
R = {}
try:
    c = ensure_game_crypto()
    a = RpfArchive.from_path(G/"x64a.rpf", crypto=c)
    d = a.read_entry_bytes(a.find_entry("data/tune/minimap.ymt"))
    R["head"] = d[:64].hex(); R["len"] = len(d); R["text"] = re.sub(r"\s+", " ", d.decode("latin1"))[:7000] if d[:1] == b"<" else d.hex()[:6000]
    a = RpfArchive.from_path(G/"x64e.rpf", crypto=c); k = a.load_nested_archive(a.find_entry("levels/gta5/minimap.rpf"))
    R["names"] = [e.name for e in k.iter_entries()]
    from fivefury import read_ydd
    y = read_ydd(k.read_entry_standalone(k.find_entry("minimap_4_4.ydd")))
    R["ydd"] = repr(y)[:1500]
    import itertools
    for f in ("x64a.rpf","x64b.rpf","x64c.rpf","x64d.rpf","x64g.rpf","update/update.rpf"):
        a = RpfArchive.from_path(G/f, crypto=c); a.load_nested_archives(recursive=False)
        for z in [a, *a.children]:
            for e in z.iter_entries():
                if re.search("minimap|pausemenu_map|pause_menu_map|mapsea", e.name.lower()) and not e.name.startswith("int"): R.setdefault("other", []).append(f + ":" + str(e.full_path))
except Exception: R["fatal"] = traceback.format_exc()
print(json.dumps(R))
