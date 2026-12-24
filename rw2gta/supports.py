"""What carries buildings that begin above the ground: pillars, stair cores and an edge beam.

The map data says that a building starts at a height (`min_height`), but never what holds it up. Towers and
galleries that rest on other parts of a landmark need nothing, bridges between two houses rest on those, and
everything else gets a regular grid of pillars and, when it is large, closed cores with the stairs.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from .shapes import Frame, Sink, offset_ok, ring_box

RAISED = 2.2                 # lower than this one cannot walk below, so the building simply stands on the ground
SPAN = 6.5                   # metres between pillars
BEAM = 0.55


def base_levels(w) -> dict[int, float]:
    """Floor level by index of all buildings on pillars that are not part of a larger one. Neighbours that touch and
    begin at the same height are one structure and share one level, whatever the ground below does."""
    up = [i for i, b in enumerate(w.buildings) if b.min_height > RAISED and not b.parent]
    if not up:
        return {}
    polys = np.array([w.buildings[i].poly for i in up], object)
    group = list(range(len(up)))

    def root(i):
        while group[i] != i:
            i = group[i] = group[group[i]]
        return i
    for i, j in zip(*shapely.STRtree(polys).query(polys, predicate="dwithin", distance=1.0)):
        if abs(w.buildings[up[i]].min_height - w.buildings[up[j]].min_height) < 0.8:
            group[root(i)] = root(j)
    out = {}
    for r in {root(i) for i in range(len(up))}:
        mine = [i for i in range(len(up)) if root(i) == r]
        xy = np.concatenate([shapely.get_coordinates(shapely.segmentize(polys[i], 6.0)) for i in mine])
        ground = w.height(*xy.T)
        clear = w.buildings[up[mine[0]]].min_height
        level = max(float(np.median(ground)) + clear, float(np.percentile(ground, 98)) + 2.7)
        out |= {up[i]: level for i in mine}
        if len(mine) > 1:
            for i in mine:
                w.buildings[up[i]].family = w.buildings[up[mine[0]]].id
    return out


def design(site, b, poly: Polygon, along) -> tuple[list, list]:
    """(pillars as (x, y, half width), cores as rings) below a raised building. `along` is its main direction."""
    near = [site.w.buildings[i] for i in site.tree.query(poly.buffer(0.6), predicate="intersects")]
    near = [o for o in near if o is not b]
    below = [o.poly for o in near if o.min_height < b.min_height - 0.5 and o.height > b.min_height - 2.0]
    free = poly.difference(shapely.union_all(below).buffer(0.4)) if below else poly
    if free.area < max(9.0, 0.3 * poly.area) or poly.area < 14:
        return [], []                                        # a tower on a roof, a turret, a balcony
    touching = [o.poly for o in near if o.min_height < RAISED and o.height > b.min_height]
    if len(touching) > 1 and poly.area < 160:                # a bridge between two houses
        ends = [np.array(p.intersection(poly.buffer(0.6)).centroid.coords[0]) for p in touching]
        if max(float(np.hypot(*(p - q))) for p in ends for q in ends) > 0.55 * math.sqrt(poly.area):
            return [], []
    ways = site.passages(poly)
    inner = free.buffer(-0.75, join_style="mitre")
    u = np.asarray(along, float)
    n = np.array((u[1], -u[0]))
    size = 0.26 if b.height - b.min_height < 9 else 0.36
    spots: list[np.ndarray] = []

    def stand(p, gap):
        if ways is not None and ways.contains(Point(p)) or any(np.hypot(*(p - q)) < gap for q in spots):
            return
        spots.append(np.asarray(p, float))

    cores = []
    if poly.area > 170:                                      # stairs and lifts come down somewhere
        want = max(1, min(4, round(poly.area / 700)))
        x0, y0, x1, y1 = inner.bounds if not inner.is_empty else poly.bounds
        line = LineString([poly.centroid.coords[0] + u * t for t in (-400, 400)]).intersection(inner)
        line = max(shapely.get_parts(line), key=lambda g: g.length, default=None) if not line.is_empty else None
        for k in range(want):
            c = np.array((line.interpolate((k + 0.5) / want, normalized=True) if line is not None else inner.representative_point()).coords[0])
            ring = np.array([c + u * s * 3.2 + n * t * 2.3 for s, t in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
            shape = Polygon(ring)
            if not shape.exterior.is_ccw:
                ring = ring[::-1]
            if inner.contains(shape) and not (ways is not None and ways.intersects(shape)):
                cores.append(ring)
    solid = shapely.union_all([Polygon(c) for c in cores]).buffer(1.2) if cores else None
    if inner.is_empty:                                       # a gallery too narrow for two rows
        parts = [poly.minimum_rotated_rectangle.centroid]
        spots.append(np.array(parts[0].coords[0]))
        return [(*p, size) for p in spots], cores
    for ring in (r for g in shapely.get_parts(inner) if g.geom_type == "Polygon" for r in (g.exterior, *g.interiors)):
        c = np.asarray(ring.simplify(0.4).coords)[:-1]
        for p in c:                                          # corners first, then even steps between them
            stand(p, 2.4)
        for p, q in zip(c, np.roll(c, -1, 0)):
            steps = max(1, round(float(np.hypot(*(q - p))) / SPAN))
            for t in range(1, steps):
                stand(p + (q - p) * t / steps, 2.4)
    c0 = np.array(poly.centroid.coords[0])
    reach = int(math.hypot(*(np.array(poly.bounds[2:]) - poly.bounds[:2])) / 2 / SPAN) + 1
    grid = [c0 + u * i * SPAN + n * j * SPAN for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)]
    for p in grid:
        if inner.contains(Point(p)):
            stand(p, 4.2)
    return [(*p, size) for p in spots if solid is None or not solid.contains(Point(p))], cores


def draw(sink: Sink, w, plan, detail: bool) -> None:
    """Pillars and cores from the ground to the underside of a raised building."""
    solid = None if detail else "CONCRETE"
    trim = "b_t_concrete"
    if plan.posts or plan.cores:
        for ring in plan.tiers[0].rings:
            back = offset_ok(ring, -0.4)
            if back is not None and detail:
                ring_box(sink, trim, back, ring, plan.z - BEAM, plan.z, "fkb")
    for x, y, r in plan.posts:
        low = float(w.height(x, y)) - 0.5
        corners = [(x + r * math.cos(a), y + r * math.sin(a)) for a in (np.arange(8 if detail else 4) + 0.5) * math.tau / (8 if detail else 4)]
        for p, q in zip(corners, corners[1:] + corners[:1]):
            f = Frame(sink, p, q, low)
            f.front(trim, 0, 0, f.length, plan.z - low, 0.0, None, solid)
    wall = plan.look.wall if not plan.look.wall.startswith("glass") else "concrete_light"
    for ring in plan.cores:
        ground = w.height(*ring.T)
        low, floor = float(np.min(ground)) - 0.5, float(np.max(ground)) + 0.06
        for i in range(4):
            f = Frame(sink, ring[i], ring[(i + 1) % 4], floor)
            f.front("b_w_" + wall, 0, low - floor, f.length, plan.z - floor, 0.0, None, solid)
            if detail and i % 2 == 0:                        # glazed entrance doors
                from .facades import cell
                m = f.length / 2
                f.box("b_t_dark", m - 1.05, 0, 0, m + 1.05, 2.4, 0.05, "flrt")
                for s in (m - 0.98, m):
                    f.front("b_door", s, 0.03, s + 0.98, 2.3, 0.06, cell("b_door", 0, 1))


def footprints(plans) -> list[Polygon]:
    """Ground that pillars and cores take up, for the navigation mesh."""
    return [shapely.box(x - r, y - r, x + r, y + r) for p in plans for x, y, r in p.posts] + [Polygon(c) for p in plans for c in p.cores]
