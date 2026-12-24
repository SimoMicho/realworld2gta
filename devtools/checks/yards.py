"""usage: python devtools/checks/yards.py LAT LON SIZE PICTURE.png [CACHE]     plan of ground cover, fences and trees"""
import sys
from pathlib import Path

import shapely
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rw2gta import ground, pipeline, props, textures, traffic, world  # noqa: E402

lat, lon, size = map(float, sys.argv[1:4])
w = world.load(lat, lon, size, Path(sys.argv[5] if len(sys.argv) > 5 else "/tmp/geo"))
w.strata = ground.plan(w, pipeline.tiles_for(w))
n = 1600
f = n / size
at = lambda c: [((x + size / 2) * f, (size / 2 - y) * f) for x, y in c]
im = Image.new("RGB", (n, n), (60, 90, 130))
d = ImageDraw.Draw(im)
from rw2gta import climate  # noqa: E402
tone = {}
for p in w.strata.patches:
    if p.kind == ground.BED:
        continue
    c = tone.setdefault(p.material, tuple(int(v) for v in climate.dress(p.material, textures.ground_texture(p.material), climate.of(w)).reshape(-1, 3).mean(0)))
    for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p.geom)):
        d.polygon(at(t.exterior.coords), fill=c)
for b in w.buildings:
    d.polygon(at(b.poly.exterior.coords), fill=(150, 70, 60) if b.kind == "house" else (120, 110, 110))
C = {"wood": (255, 190, 90), "chain": (230, 230, 230), "rail": (255, 120, 60), "hedge": (20, 255, 20), "lowhedge": (120, 255, 120)}
for line, kind, *_ in w.fences:
    d.line(at(line.coords), fill=C.get(kind, (255, 255, 0)), width=3)
for i in props.place(w, traffic.Graph(w)).items:
    m, r = props.MODELS[i[0]], 1
    if m.kind in ("tree", "bush", "rock"):
        r = m.height * i[4] * 0.22 * f
        x, y = at([(i[1], i[2])])[0]
        d.ellipse((x - r, y - r, x + r, y + r), outline=(0, 60, 0) if m.kind == "tree" else (90, 160, 60))
im.save(sys.argv[4])
print(w.climate, len(w.fences), "fences")
