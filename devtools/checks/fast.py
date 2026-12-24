"""usage: python devtools/checks/fast.py LAT LON SIZE OUT_DIR [CACHE] [winter]     map for the app's preview without the game files, much quicker"""
import dataclasses
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rw2gta import navmesh, pipeline, traffic, world  # noqa: E402
from rw2gta import grass, chart  # noqa: E402

lat, lon, size = map(float, sys.argv[1:4])
out, t = Path(sys.argv[4]), time.time()
if "winter" in sys.argv:
    world.World.options = dataclasses.replace(world.World.options, season="winter")
w = world.load(lat, lon, size, Path(sys.argv[5] if len(sys.argv) > 5 else "/tmp/geo"))
print(f"loaded {time.time() - t:.0f} s", w.climate)
navmesh.build = traffic.build = grass.build = lambda *a, **k: {}
chart.files = lambda w: {}


def no_pack(name, assets, coll, images, out, **kw):
    out.mkdir(parents=True, exist_ok=True)
    (out / "dlc.rpf").write_bytes(b"")
    return out / "dlc.rpf"


pipeline.export = no_pack
pipeline.generate(w, out)
print(f"done {time.time() - t:.0f} s", Counter(p[0] for p in w.placed if p[0] in ("tree", "bush")), {k: round(g.area) for k, g in w.ground.items()})
