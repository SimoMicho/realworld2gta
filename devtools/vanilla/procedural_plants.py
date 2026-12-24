
import json, collections, pathlib, traceback, re
import xml.etree.ElementTree as ET
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G = pathlib.Path(__import__("os").environ["GTA"])
R = {}
try:
    c = ensure_game_crypto()
    a = RpfArchive.from_path(G/"update"/"update.rpf", crypto=c)
    x = ET.fromstring(a.read_entry_bytes(a.find_entry("common/data/materials/procedural.meta")))
    tags = [(i, e.findtext("name"), e.findtext("procObjTag") or "", e.findtext("plantTag") or "") for i, e in enumerate(x.find(".//procTagTable"))]
    P = collections.defaultdict(list)
    v = lambda e, n: e.find(n).get("value")
    for e in x.find(".//plantInfos"):
        P[e.findtext("Tag").lower()].append([v(e,"ScaleXY")[:4], v(e,"ScaleZ")[:4], v(e,"Density")[:5], v(e,"Color")[4:], v(e,"GroundColor")[4:], v(e,"ModelId"), v(e,"TextureId")])
    R["tags"] = [f"{i} {n}|{o}|" + ";".join(",".join(q) for q in P[pl.lower()][:3]) for i, n, o, pl in tags if pl and not re.search("sea|coral", n.lower())]
    for f, n in (("x64e.rpf", "levels/gta5/minimap.rpf"), ("x64b.rpf", "data/cdimages/scaleform_minimap.rpf"), ("update/update.rpf", "x64/patch/data/cdimages/scaleform_minimap.rpf")):
        a = RpfArchive.from_path(G/f, crypto=c); k = a.load_nested_archive(a.find_entry(n))
        R[n + "@" + f] = [e.name for e in k.iter_entries()][:60]
except Exception: R["fatal"] = traceback.format_exc()
print(json.dumps(R, indent=0))
