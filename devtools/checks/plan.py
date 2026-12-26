"""Picture of the ground plan from above, with traffic lanes, lights and signs. Takes seconds where a whole map takes minutes.

usage: python devtools/checks/plan.py LAT LON SIZE_M OUT.png [CACHE_DIR] [X Y WIDTH_M]     the last three zoom in, local metres
Red dots: lights. Orange: stop signs. Magenta: other signs. Cyan: car lanes.
"""
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rw2gta import ground, mesh, pipeline, props, signs, traffic, world  # noqa: E402

COLOUR = {"road": "#4a4a4e", "lot": "#5b5b60", "parking": "#6a6a78", "sidewalk": "#c9c6bd", "paving": "#c7ae8c", "drive": "#e0dccb",
          "mark_white": "#ffffff", "mark_yellow": "#ffc400", "zebra": "#e8e8ff", "grass": "#7ea35c", "forest": "#4f7a3d",
          "concrete": "#a3a3a3", "gravel": "#b09a72", "cobble": "#8d7f74", "seabed": "#4d7fb0", "pool": "#59c1e0", "sand": "#e6d59a", "dirt": "#94714d", "rail": "#101018"}


def draw(w, s, path, x, y, width, px=1500):
    k = px / width
    im = Image.new("RGB", (px, px), "#ff00ff")
    d = ImageDraw.Draw(im)
    at = lambda c: [((a - x + width / 2) * k, (y + width / 2 - b) * k) for a, b in np.asarray(c)[:, :2]]
    view = shapely.box(x - width / 2, y - width / 2, x + width / 2, y + width / 2)
    for q in s.patches:                                      # triangles: PIL cannot draw holes
        for g in shapely.get_parts(shapely.intersection(q.geom, view)):
            if g.geom_type == "Polygon" and g.area > 0:
                for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
                    d.polygon(at(t.exterior.coords), COLOUR.get(q.material, "#d070d0"))
    for q in s.patches:                                      # paint again, or it is thinner than a pixel
        if q.material.startswith("mark"):
            for g in shapely.get_parts(shapely.intersection(q.geom, view)):
                if g.geom_type == "Polygon":
                    d.line(at(g.exterior.coords), COLOUR[q.material], 1)
    for q in s.decks:
        d.line(at(q.outline.exterior.coords), "#ff3030", 3)
    for b in w.buildings:
        d.polygon(at(b.poly.exterior.coords), "#8a4b3c")
    g = traffic.Graph(w)
    for l in g.links:
        a, b = g.xy[l.a], g.xy[l.b]
        d.line(at((a, b)), "#00d0d0", 1)
        if width < 400:
            c = at([(a + b) / 2])[0]
            d.text(c, f"{l.forward}/{l.backward}", "#00ffff")
    p = props.place(w, g)
    for name, a, b, *_ in p.items:
        kind = props.MODELS[name].kind
        c = {"signal": "#ff2020", "stop": "#ff9000", "light": "#ffffa0"}.get(kind)
        if c:
            u, v = at([(a, b)])[0]
            r = max(2, 0.7 * k)
            d.ellipse((u - r, v - r, u + r, v + r), c)
    meshes = [mesh.MeshBuilder() for _ in w.tiles]
    signs.build(w, w.tiles, meshes)
    for a, b, what in w.signs:
        u, v = at([(a, b)])[0]
        d.ellipse((u - 3, v - 3, u + 3, v + 3), "#ff00ff")
        if width < 300:
            d.text((u + 5, v - 5), what[1] if isinstance(what, tuple) else what, "#600060")
    im.save(path)


if __name__ == "__main__":
    lat, lon, size = map(float, sys.argv[1:4])
    w = world.load(lat, lon, size, Path(sys.argv[5] if len(sys.argv) > 5 else "/tmp/geo"))
    from rw2gta import terrain
    terrain.grade(w)
    w.tiles = pipeline.tiles_for(w)
    w.strata = s = ground.plan(w, w.tiles)
    views = [tuple(map(float, sys.argv[6:9]))] if len(sys.argv) > 8 else [(0, 0, size)]
    for v in views:
        draw(w, s, sys.argv[4], *v)
