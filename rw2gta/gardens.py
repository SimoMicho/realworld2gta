"""Back yards: which land belongs to which house, and the fences, hedges, walls, patios and beds on it.

Parcels are not in any worldwide data, but houses, streets, drives and walks are. Every house gets the land that is nearer to
it than to its neighbours; the part behind the line of its front wall is the back yard. Fences follow the borders between back
yards, leave drives, paths and one gate free, and look as is usual in the region. Mapped fences, hedges and walls
(`World.barriers`) are built where they really are, and nothing is invented beside them.
"""
from __future__ import annotations

import random
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from . import climate
from .shapes import Sink
from .sports import _bar, _mesh
from .styles import region
from .world import World

DEEP = 34.0                  # land this far from a house is nobody's
OFF_WALK = 0.9               # a fence keeps this distance from pavements
# region: (share of back yards with a fence, kinds by weight, share of front gardens with one, kinds by weight)
CUSTOM = {
    "us": (0.6, "wood wood wood chain chain rail", 0.0, ""), "us_midwest": (0.5, "wood wood chain chain rail", 0.0, ""),
    "us_mountain": (0.6, "wood wood rail rail", 0.0, ""), "us_sw": (0.95, "block block wood", 0.0, ""),
    "uk": (0.95, "wood wood wood hedge brick", 0.75, "lowbrick lowbrick hedge lowhedge"), "nordic": (0.55, "hedge hedge rail wood", 0.5, "lowhedge rail"),
    "med": (0.9, "render render hedge chain", 0.8, "lowrender lowrender lowhedge"), "france": (0.9, "hedge hedge render chain", 0.75, "lowrender lowhedge hedge"),
    "europe": (0.85, "hedge hedge chain wood", 0.65, "lowhedge hedge rail lowrender"), "alps": (0.4, "rail hedge", 0.3, "rail lowhedge"),
    "balkan": (0.85, "chain wood render", 0.7, "chain lowrender"), "desert": (0.95, "render", 0.9, "render"),
    "tropic": (0.75, "render block chain", 0.7, "lowrender render"), "asia": (0.85, "block hedge", 0.7, "lowrender lowhedge"), "south_asia": (0.8, "render block", 0.8, "render lowrender"), "latin": (0.9, "render block brick", 0.8, "render rail lowrender"), "china": (0.8, "render block", 0.6, "render lowrender"),
    "russia": (0.9, "wood wood metal chain", 0.85, "wood rail metal"), "lowlands": (0.85, "hedge hedge wood", 0.75, "lowhedge lowhedge lowbrick"), "oceania": (0.95, "wood wood wood metal", 0.4, "lowbrick lowhedge rail"),
    "cape": (0.95, "render block brick", 0.9, "render metal brick"), "levant": (0.8, "stone render", 0.8, "stone lowrender"), "flat": (0.85, "render block", 0.75, "lowrender render"),
}
HEIGHT = {"wood": 1.8, "chain": 1.25, "rail": 1.15, "block": 1.9, "brick": 1.8, "render": 2.0, "hedge": 1.7, "lowhedge": 0.95, "lowbrick": 0.8, "lowrender": 0.95,
          "metal": 1.5, "stone": 1.1}
SKIN = {"brick": "b_w_brick_red", "lowbrick": "b_w_brick_red", "stone": "wall"}


def _dice(plan) -> random.Random:
    c = plan.b.poly.centroid
    return random.Random(zlib.crc32(f"yard {c.x:.0f} {c.y:.0f}".encode()))


def _front(plan):
    return next((e for e in plan.tiers[0].edges[0] if e.front), None)


def _parcels(plans, land, extent) -> list:
    """The land nearest to each house."""
    pts, owner, houses = [], [], np.array([p.b.poly for p in plans], object)
    tree = shapely.STRtree(houses)
    for i, p in enumerate(plans):
        c = np.concatenate((shapely.get_coordinates(shapely.segmentize(p.b.poly.exterior, 2.5))[:-1], _strip(p, i, tree)))
        c = np.unique(np.round(c, 1), axis=0)                # points of touching houses must not almost coincide
        pts.append(c)
        owner.append(np.full(len(c), i))
    pts, owner = np.concatenate(pts), np.concatenate(owner)
    _, first = np.unique(pts, axis=0, return_index=True)
    first.sort()
    pts, owner = pts[first], owner[first]
    cells = shapely.get_parts(shapely.voronoi_polygons(MultiPoint(pts), extend_to=extent))
    a, b = shapely.STRtree(cells).query(shapely.points(pts), predicate="intersects")
    of = np.full(len(cells), -1)
    of[b] = owner[a]
    order = np.argsort(of, kind="stable")
    cells, of = cells[order], of[order]
    cells = shapely.make_valid(cells)

    def join(parts):
        try:
            return shapely.union_all(parts)
        except shapely.errors.GEOSException:
            return shapely.union_all(shapely.buffer(parts, 0.01)).buffer(0)

    merged = [join(cells[of == i]) for i in range(len(plans))]
    try:                                                     # straight borders that still fit together
        merged = shapely.coverage_simplify(np.array(merged, object), 3.0, simplify_boundary=False)
    except (shapely.errors.GEOSException, TypeError):
        pass
    shapely.prepare(land)
    return [shapely.intersection(m, p.b.poly.buffer(DEEP, quad_segs=3)).intersection(land) for m, p in zip(merged, plans)]


def _strip(p, i, tree) -> np.ndarray:
    """Points behind and in front of a house as if it went on there, so that borders between neighbours run straight back."""
    e = _front(p)
    u = (e.b - e.a) / max(e.length, 0.1)
    n = np.array((u[1], -u[0]))
    m = (e.a + e.b) / 2
    c = shapely.get_coordinates(p.b.poly) - m
    s, d, out = c @ u, c @ n, []
    for way, start, most in ((-1, -d.min(), 16.0), (1, d.max(), 6.0)):
        a = m + u * (s.min() + s.max()) / 2 + n * way * start
        ray = LineString((a + n * way * 0.3, a + n * way * 40))
        hits = [ray.intersection(tree.geometries[k]).distance(Point(a)) for k in tree.query(ray, predicate="intersects") if k != i]
        reach = min(most, 0.42 * min(hits, default=40.0))
        for t in np.arange(2.5, reach, 2.5):
            for v in np.linspace(s.min() + 0.5, s.max() - 0.5, max(2, int(np.ptp(s) / 2.5))):
                out.append(m + u * v + n * way * (start + t))
    if not out:
        return np.zeros((0, 2))
    out = np.array(out)
    near = tree.query_nearest(shapely.points(out), all_matches=False)[1]
    return out[near == i]


def _beside(geom, house):
    """The pieces of a parcel that touch its house."""
    near = house.buffer(1.0)
    return unary_union([g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 6 and g.intersects(near)])


def _behind(e, deep) -> Polygon:
    """Everything further back than `deep` metres behind a front wall."""
    u = (e.b - e.a) / max(e.length, 0.1)
    n, m = np.array((u[1], -u[0])), (e.a + e.b) / 2
    p = m - n * deep
    return Polygon([p + u * 80, p - u * 80, p - u * 80 - n * 90, p + u * 80 - n * 90])


def plan(w: World, open_land, hard, walks) -> dict[str, list]:
    """Lay out all gardens. Returns ground patches by material: [(shape, angle)]. Sets `w.fences` and `w.yard_gear`."""
    w.fences, w.yard_gear, out = [], [], {}
    c, where = climate.of(w), region(w.lat0, w.lon0, w)
    real = _mapped(w, hard)
    made = getattr(w, "building_plans", (None, ()))[1]
    homes = [p for p in made if p.kind == "house" and not p.raised and not p.b.parent and p.b.poly.area > 30 and _front(p) is not None]
    if not homes or open_land is None or open_land.is_empty:
        return out
    share, kinds, share_front, kinds_front = CUSTOM[where] if not c.treeless else (0.4, "wood rail", 0.1, "rail")   # no hedge grows there
    if c.group in ("tundra", "ice", "taiga"):
        share, share_front = share * 0.4, share_front * 0.3
    kinds, kinds_front = kinds.split(), kinds_front.split()
    around = unary_union([hard, *(b.poly for b in w.buildings)])
    walls = shapely.STRtree([b.poly for b in w.buildings])
    blocked, away = hard.buffer(0.35), walks.buffer(OFF_WALK)
    shapely.prepare(blocked)
    known = real.buffer(2.5) if real is not None else Polygon()
    parcels = _parcels(homes, open_land, w.extent)
    lines: list = []
    tree_of: list = []
    for p, land in zip(homes, parcels):
        rnd, e, house = _dice(p), _front(p), p.b.poly
        land = _beside(land, house)
        if land.is_empty or land.area < 25:
            continue
        if rnd.random() < c.look[4] and c.look[4] < 1:       # a watered lawn in a dry place
            out.setdefault("grass", []).append((land.buffer(-0.5), 0.0))
        depth = _depth(house, e)
        back = land.intersection(_behind(e, min(0.35 * depth, 4.0))).difference(away)
        back = _beside(back.buffer(-0.6).buffer(0.6, join_style="mitre", mitre_limit=1.5), house)
        fenced = back.area > 45 and rnd.random() < share
        kind = rnd.choice(kinds)
        tone = p.look.wall if hasattr(p.look, "wall") else ""
        if fenced:
            ring = back.boundary.difference(known) if not known.is_empty else back.boundary
            near = [house, *(walls.geometries[k] for k in walls.query(back, predicate="intersects"))]
            ring = ring.difference(unary_union(near).buffer(0.25, join_style="mitre")).difference(blocked)
            ring = ring.simplify(0.35)
            gate = _gate(ring, e, back, min(0.35 * depth, 4.0))
            if gate is not None:
                ring = ring.difference(gate.buffer(0.6, quad_segs=2))
            tree_of.append((ring, kind, tone))
        if share_front and rnd.random() < share_front:
            lawn = land.difference(back.buffer(0.1))
            edge = lawn.buffer(-0.3, join_style="mitre").boundary.intersection(walks.buffer(1.1))
            edge = edge.difference(blocked).difference(known)
            lines.append((edge, rnd.choice(kinds_front), tone))
        if back.area > 60:
            _furnish(w, p, e, back, depth, c, where, rnd, out, blocked)
    # neighbours share one fence: the first one built wins
    done: list = []
    index = shapely.STRtree([r for r, *_ in tree_of]) if tree_of else None
    for i, (ring, kind, tone) in enumerate(tree_of):
        others = [done[j] for j in index.query(ring, predicate="dwithin", distance=0.6) if j < i]
        ring = ring.difference(unary_union(others).buffer(0.55, cap_style="flat")) if others else ring
        done.append(ring)
        lines.append((ring, kind, tone))
    shapely.prepare(around)
    for g, kind, tone in lines:
        whole = [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 0.05]
        merged = shapely.line_merge(shapely.multilinestrings(whole)) if whole else shapely.LineString()
        for p in shapely.get_parts(merged):
            if p.geom_type == "LineString" and p.length > 1.4:
                w.fences.append((p, kind, tone))
    if getattr(w, "turns", None):                             # no fence where cars cut the corner
        ways = unary_union(w.turns)
        w.fences = [(p, *rest) for g, *rest in w.fences for p in (shapely.get_parts(g.difference(ways)) if g.intersects(ways) else (g,)) if p.length > 0.8]
    return out


def _depth(house, e) -> float:
    u = (e.b - e.a) / max(e.length, 0.1)
    n = np.array((u[1], -u[0]))
    d = shapely.get_coordinates(house) @ n
    return float(np.ptp(d))


def _gate(ring, e, back, deep):
    """The middle of the stretch that closes the gap beside the house."""
    u = (e.b - e.a) / max(e.length, 0.1)
    n, m = np.array((u[1], -u[0])), (e.a + e.b) / 2
    p = m - n * deep
    line = LineString((p - u * 60, p + u * 60)).buffer(0.4)
    parts = [g for g in shapely.get_parts(ring.intersection(line)) if g.length > 1.5]
    return max(parts, key=lambda g: g.length).interpolate(0.5, normalized=True) if parts else None


def _mapped(w: World, hard):
    """Fences, hedges and walls that somebody drew. Returns them as one line."""
    all_ = []
    houses = unary_union([b.poly for b in w.buildings]).buffer(0.2) if w.buildings else Polygon()
    road = w.extent.intersection(hard)
    for line, cls, tags in getattr(w, "barriers", ()):
        kind = {"hedge": "hedge", "wall": "stone", "city_wall": "stone", "retaining_wall": "stone"}.get(cls)
        if kind is None:
            made = str(tags.get("fence_type", "")) + str(tags.get("material", ""))
            kind = "wood" if "wood" in made else "chain" if any(k in made for k in ("chain", "wire", "net")) else "rail" if any(k in made for k in ("rail", "split", "pole")) else "metal"
        try:
            high = min(max(float(str(tags.get("height", "")).split()[0]), 0.4), 5.0)
        except (ValueError, IndexError):
            high = HEIGHT[kind]
        if cls == "retaining_wall":
            high = min(high, 0.9)                            # the ground is already higher behind it
        all_.append(line)
        clear = line.difference(houses).difference(road)
        for p in shapely.get_parts(shapely.line_merge(clear) if clear.geom_type == "MultiLineString" else clear):
            if p.geom_type == "LineString" and p.length > 0.8:
                w.fences.append((p.simplify(0.1), kind, "", high))
    return unary_union(all_) if all_ else None


def _furnish(w, p, e, back, depth, c, where, rnd, out, blocked):
    """A patio at the back wall with something on it, sometimes a bed of vegetables."""
    u = (e.b - e.a) / max(e.length, 0.1)
    n = np.array((u[1], -u[0]))
    middle = (e.a + e.b) / 2 - n * depth
    turn = float(np.arctan2(u[1], u[0]))
    at = lambda s, d: middle + u * s - n * d
    rect = lambda s0, d0, s1, d1: Polygon([at(s0, d0), at(s1, d0), at(s1, d1), at(s0, d1)])
    inner = back.buffer(-0.5)
    if inner.is_empty:
        return
    wide, deep = rnd.uniform(3.6, 5.6), rnd.uniform(2.8, 3.8)
    reach = max(e.length / 2 - wide / 2, 0.5)
    for s in (rnd.uniform(-reach, reach), 0.0):
        shape = rect(s - wide / 2, -0.8, s + wide / 2, deep).difference(p.b.poly)
        free = rect(s - wide / 2, 0.7, s + wide / 2, deep)
        if inner.covers(free) and not blocked.intersects(free):
            deck = where.startswith("us") and where != "us_sw" or where in ("nordic",)
            out.setdefault("planks" if deck and rnd.random() < 0.5 else "paving", []).append((shape, turn))
            yaw = turn + rnd.uniform(-0.3, 0.3)
            if rnd.random() < 0.55:
                x, y = at(s - 0.5, deep * 0.55)
                w.yard_gear.append((rnd.choice(("prop_table_03", "prop_table_04")), x, y, yaw))
                for t in (0.0, np.pi):
                    q = np.array((x, y)) + 0.85 * np.array((np.cos(yaw + t), np.sin(yaw + t)))
                    w.yard_gear.append(("prop_chair_01a", *q, yaw + t - np.pi / 2 + np.pi))
            if rnd.random() < 0.35:
                w.yard_gear.append((rnd.choice(("prop_bbq_1", "prop_bbq_5")), *at(s + wide / 2 - 0.8, 1.0), turn + np.pi))
            if c.group in ("desert", "savanna", "jungle", "dry", "warm", "steppe") and rnd.random() < 0.4 or rnd.random() < 0.12:
                w.yard_gear.append(("prop_patio_lounger1", *at(s + wide / 2 - 0.9, deep - 1.2), turn + rnd.uniform(-0.2, 0.2)))
            break
    if c.group not in ("desert", "ice", "tundra", "colddesert") and rnd.random() < (0.12 if where.startswith("us") else 0.25):
        x0, y0, x1, y1 = inner.bounds
        for _ in range(6):
            q = np.array((rnd.uniform(x0, x1), rnd.uniform(y0, y1)))
            bed = Polygon([q + u * a - n * b for a, b in ((-1.6, -1.1), (1.6, -1.1), (1.6, 1.1), (-1.6, 1.1))])
            if inner.contains(bed) and bed.distance(p.b.poly) > 3 and not blocked.intersects(bed):
                out.setdefault("field", []).append((bed, turn))
                break
    if c.group in ("taiga", "tundra", "cold") and rnd.random() < 0.12:
        spot = at(-e.length / 2 - 0.9, -depth / 2)
        if inner.contains(Point(spot).buffer(0.5)):
            w.yard_gear.append(("prop_woodpile_01a", *spot, float(np.arctan2(n[1], n[0])) - np.pi / 2))


# ---------------------------------------------------------------- building them

def _slab(sink, mat, a, b, za, zb, run, high, thick, size, collide, cap=None, ends=(True, True)):
    """An upright panel that follows the ground from a to b."""
    d = b - a
    ln = float(np.hypot(*d))
    side = np.array((d[1], -d[0])) / ln * thick / 2
    low, r0, r1 = 0.35, run / size, (run + ln) / size
    v = lambda z: (high - z) / size
    for s, p, q, zp, zq, u0, u1 in ((side, a, b, za, zb, r0, r1), (-side, b, a, zb, za, r1, r0)):
        sink.face(mat, [(*(p + s), zp - low), (*(q + s), zq - low), (*(q + s), zq + high), (*(p + s), zp + high)],
                  [(u0, v(-low)), (u1, v(-low)), (u1, v(high)), (u0, v(high))], collide)
    over = 0.05 if cap else 0.0
    s = side * (1 + 2 * over / thick)
    t = 1 if cap else size
    sink.face(cap or mat, [(*(a + s), za + high + over), (*(b + s), zb + high + over), (*(b - s), zb + high + over), (*(a - s), za + high + over)],
              [(0, 0), (ln / t, 0), (ln / t, thick / t), (0, thick / t)], collide)
    if cap:
        for q, p1, p2, z1, z2 in ((s, a, b, za, zb), (-s, b, a, zb, za)):
            sink.face(cap, [(*(p1 + q), z1 + high - 0.03), (*(p2 + q), z2 + high - 0.03), (*(p2 + q), z2 + high + over), (*(p1 + q), z1 + high + over)],
                      [(0, 0), (ln, 0), (ln, 0.08), (0, 0.08)])
    for on, p, z, s in ((ends[0], a, za, side), (ends[1], b, zb, -side)):
        if on:
            sink.face(mat, [(*(p - s), z - low), (*(p + s), z - low), (*(p + s), z + high), (*(p - s), z + high)],
                      [(0, v(-low)), (thick / size, v(-low)), (thick / size, v(high)), (0, v(high))])


def build(w: World, tiles, out) -> None:
    """Add all fences to the ground meshes."""
    tree, sinks = shapely.STRtree(tiles), {}
    for line, kind, tone, *own in getattr(w, "fences", ()):
        high = own[0] if own else HEIGHT[kind]
        step = 2.4 if kind in ("wood", "chain", "rail", "metal") else 4.0
        c = shapely.get_coordinates(line.segmentize(step))
        z = w.surface(c[:, 0], c[:, 1])
        hit = tree.query(shapely.points((c[:-1] + c[1:]) / 2), predicate="intersects")
        where = np.full(len(c) - 1, -1)
        where[hit[0]] = hit[1]
        run = 0.0
        for k in range(len(c) - 1):
            a, b, za, zb = c[k], c[k + 1], float(z[k]), float(z[k + 1])
            ln = float(np.hypot(*(b - a)))
            if ln < 0.05 or where[k] < 0 or abs(za - zb) > 1.2 * ln + 0.3:
                continue
            sink, ends = sinks.setdefault(int(where[k]), Sink()), (k == 0, k == len(c) - 2)
            if kind == "wood":
                _slab(sink, "y_fence", a, b, za, zb, run, high, 0.06, 1.8, "WOOD_SOLID_SMALL", ends=ends)
            elif kind in ("hedge", "lowhedge"):
                bump = 0.05 * np.sin(run * 1.7)
                _slab(sink, "y_hedge", a, b, za + bump, zb + bump, run, high, 0.75 if kind == "hedge" else 0.55, 1.5, "BUSHES", ends=ends)
            elif kind == "chain":
                _mesh(sink, a, b, za, zb, high, 0.4)
            elif kind == "rail":
                for h in (0.45, 0.8, high - 0.05):
                    _bar(sink, (*a, za + h), (*b, zb + h), 0.045, "b_t_wood" if tone else "b_t_white", "WOOD_SOLID_SMALL" if h > 1 else None)
                _bar(sink, (*a, za - 0.3), (*a, za + high), 0.06, "b_t_wood" if tone else "b_t_white")
            elif kind == "metal":
                for h in (0.12, high - 0.05):
                    _bar(sink, (*a, za + h), (*b, zb + h), 0.025, "b_t_dark")
                n = max(1, round(ln / 0.3))
                for i in range(n):
                    p, zp = a + (b - a) * i / n, za + (zb - za) * i / n
                    _bar(sink, (*p, zp - 0.2), (*p, zp + high), 0.035 if i == 0 else 0.012, "b_t_dark", "METAL_SOLID_MEDIUM" if i == 0 else None)
            else:
                mat = SKIN.get(kind) or ("b_w_" + tone if kind in ("render", "lowrender") and tone.startswith("stucco") else "concrete" if kind == "block" else "b_w_stucco_cream")
                size = 1.0 if mat.startswith("b_") else 4.0
                _slab(sink, mat, a, b, za, zb, run, high, 0.2, size, "CONCRETE", "b_t_stone", ends)
            run += ln
    for i, sink in sinks.items():
        sink.flush(out[i])
