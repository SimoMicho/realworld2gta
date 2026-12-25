"""usage: python devtools/checks/fast.py LAT LON SIZE OUT_DIR [CACHE] [winter]     map for the app's preview without the game files, much quicker"""
import dataclasses
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rw2gta import blocks, chart, export, life, pipeline, world  # noqa: E402

lat, lon, size = map(float, sys.argv[1:4])
out, t = Path(sys.argv[4]), time.time()
if "winter" in sys.argv:
    world.World.options = dataclasses.replace(world.World.options, season="winter")
blocks.tidy = lambda size: size
w = world.load(lat, lon, size, Path(sys.argv[5] if len(sys.argv) > 5 else "/tmp/geo"))
print(f"loaded {time.time() - t:.0f} s", w.climate)
life.DISABLED = {"ynd", "ynv", "grass"}
chart.files = lambda w: {}
blocks.WHOLE = 1e9                                           # in one piece: other processes would not know about these changes
export.write_models, export.write_collision = (lambda *a, **k: []), (lambda *a, **k: None)
pipeline.write_textures = pipeline.write_lists = lambda *a, **k: None


def no_pack(name, stream, out, hidden=()):
    (out / "dlc.rpf").write_bytes(b"")
    return out / "dlc.rpf"


pipeline.write_pack = no_pack
pipeline.generate(w, out)
print(f"done {time.time() - t:.0f} s", Counter(p[0] for p in w.placed if p[0] in ("tree", "bush")), {k: round(g.area) for k, g in w.ground.items()})
