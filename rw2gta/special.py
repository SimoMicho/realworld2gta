"""Structures that are no buildings with walls and windows: canopies and gas stations, tanks, greenhouses, car parks,
stadiums, water towers, masts, chimneys, wind turbines and pylons.

`find` picks them out of the map data, `draw` and `draw_point` model them. The far version (detail=False) is also the
collision shape, so everything one can hit is in both.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from .facades import cell
from .shapes import Frame, Sink, flat_face, offset_ok, ring_box
from .world import STREETS, Building, World

CANOPY = {"roof", "carport", "shelter", "canopy"}
TANK = {"silo", "storage_tank", "digester", "slurry_tank", "water_tank", "gasometer"}
GLASS = {"greenhouse", "glasshouse"}
FARM = {"barn", "cowshed", "stable", "sty", "farm_auxiliary"}
POINTS = {"water_tower": (5.0, 32.0), "silo": (3.0, 14.0), "storage_tank": (6.0, 8.0), "communication_tower": (2.6, 48.0), "mobile_phone_tower": (1.2, 28.0), "chimney": (2.0, 42.0),
          "wind_turbine": (2.0, 80.0), "power_tower": (2.6, 27.0), "cooling_tower": (28.0, 90.0), "lighthouse": (3.5, 26.0), "observation_tower": (3.0, 24.0), "minaret": (2.0, 28.0)}
FUEL_PAINT = ("b_t_red", "b_t_green", "b_t_blue", "b_t_bronze")
PUMPS = ("prop_gas_pump_1a", "prop_gas_pump_1b", "prop_gas_pump_1c", "prop_gas_pump_1d")


@dataclasses.dataclass
class Structure:
    """Something that is a point in the map data."""
    kind: str
    x: float
    y: float
    r: float
    height: float
    angle: float = 0.0
    use: str = ""


# ---------------------------------------------------------------- choosing

def find(w: World, infrastructure=()) -> None:
    """Mark special buildings, add tanks and towers that are mapped as infrastructure, and lay out gas stations.

    `infrastructure`: (geometry in local metres, class, height or None, tags).
    """
    w.structures, w.wires, w.pumps, w.forecourts, w.price_signs = [], [], [], [], []
    tree = shapely.STRtree([b.poly for b in w.buildings])
    added, towers = [], []
    for g, cls, height, tags in infrastructure:
        if cls == "generator" and tags.get("generator:source") == "wind":
            cls, height = "wind_turbine", height or _number(tags.get("height:hub"))
        if cls == "power_line" and g.geom_type == "LineString":
            w.wires.append(np.asarray(g.coords)[:, :2])
        if cls not in POINTS or not w.extent.contains(g):
            continue
        r, usual = POINTS[cls]
        if g.geom_type.endswith("Polygon"):
            r = math.sqrt(g.area / math.pi)
            if len(tree.query(g.buffer(-0.5), predicate="intersects")):
                continue                                     # in the building data as well
        elif g.geom_type != "Point":
            continue
        c = g.centroid
        if cls not in ("power_tower",) and any(math.hypot(c.x - s.x, c.y - s.y) < 6 for s in w.structures):
            continue
        s = Structure(cls, c.x, c.y, float(np.clip(r, 0.8, 45)), float(np.clip(height or usual, 3, 260)))
        w.structures.append(s)
        if cls == "power_tower":
            towers.append(s)
        else:
            added.append(Point(c.x, c.y).buffer(s.r if cls in ("storage_tank", "silo", "chimney") else min(s.r, 3.0), quad_segs=3))
    for s in towers:                                         # cross arms stand square to the wires
        near = min(w.wires, key=lambda l: LineString(l).distance(Point(s.x, s.y)), default=None)
        if near is not None and len(near) > 1:
            line = LineString(near)
            t = line.project(Point(s.x, s.y))
            a, b = line.interpolate(max(t - 5, 0)), line.interpolate(t + 5)
            s.angle = math.atan2(b.y - a.y, b.x - a.x)
    w.obstacles = added
    pitches = [a.poly for a in w.areas if a.cls in ("pitch", "track", "stadium")]
    for b in w.buildings:
        if b.parent or b.min_height > 2.2 and b.cls not in CANOPY:
            continue
        compact = 4 * math.pi * b.poly.area / b.poly.length ** 2
        if b.cls in CANOPY and b.poly.area > 5:
            b.special, b.height = "canopy", float(np.clip(b.height if b.height_known else 3.4, 2.7, 12.0))
        elif b.cls in TANK or b.cls == "" and b.kind == "industrial" and compact > 0.95 and not b.poly.interiors:
            b.special = "tank"
            if not b.height_known:
                b.height = 12.0 if b.cls == "silo" else min(9.0, 1.5 * math.sqrt(b.poly.area))
        elif b.cls in GLASS:
            b.special, b.height = "greenhouse", min(b.height, 6.0) if b.height_known else 4.2
        elif b.cls == "parking" and b.poly.area > 250 and (b.floors > 1 or b.height > 4.5):
            b.special = "carpark"
        elif b.cls in ("stadium", "grandstand"):
            b.special = "stand" if b.cls == "grandstand" or _arena(b, pitches) is None and any(p.distance(b.poly) < 25 for p in pitches) else \
                "stadium" if _arena(b, pitches) is not None else ""
            if b.special and not b.height_known:
                b.height = 7.0 if b.special == "stand" else 18.0
        elif b.cls == "ger":
            b.special, b.height = "ger", 2.6
    _gas_stations(w)
    for b in w.buildings:
        if b.special:
            b.kind = "industrial"
            if b.special == "canopy":
                b.min_height = b.height - 0.3                # one walks, drives and parks below


def _number(text):
    try:
        return float(str(text).split()[0])
    except (ValueError, IndexError):
        return None


def _arena(b: Building, pitches):
    """The field inside a stadium: a hole in its outline or a mapped pitch that its outline surrounds."""
    holes = [Polygon(r) for r in b.poly.interiors if Polygon(r).area > 900]
    if holes:
        return max(holes, key=lambda p: p.area)
    inside = [p for p in pitches if b.poly.buffer(-8).contains(p) and p.area > 1500]
    return max(inside, key=lambda p: p.area).buffer(5, join_style="mitre") if inside else None


def axes(poly: Polygon):
    """(centre, long unit vector, short unit vector, length, width) of the tightest rectangle."""
    c = shapely.get_coordinates(orient(shapely.minimum_rotated_rectangle(poly), 1.0))[:4]
    if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
        c = np.roll(c, -1, 0)
    a, b = c[1] - c[0], c[2] - c[1]
    la, lb = float(np.hypot(*a)), float(np.hypot(*b))
    return c.mean(0), a / max(la, 1e-6), b / max(lb, 1e-6), la, lb


def _gas_stations(w: World) -> None:
    """Every fuel station gets its canopy (the mapped one, else one in front of the shop), pumps and a price sign."""
    streets = [r for r in w.roads if r.cls in STREETS and not r.tunnel and not r.bridge and len(r.line) > 1]
    if not streets:
        return
    lines = [LineString(r.line) for r in streets]
    everything = [(LineString(r.line), r.width / 2) for r in w.roads if r.drivable and len(r.line) > 1]
    way = shapely.STRtree([g for g, _ in everything])
    tree, roofs = shapely.STRtree(lines), [b for b in w.buildings if b.special == "canopy" and 35 < b.poly.area < 2200]
    done: list[Point] = []

    def free(p, gap=1.5):
        return w.extent.contains(p) and not p.intersects(w.water) and not any(b.poly.distance(p) < gap for b in w.buildings) and \
            not any(everything[i][0].distance(p) < everything[i][1] + 1.0 for i in way.query(p, predicate="dwithin", distance=12))

    for p in w.places:
        if p.use != "fuel" or any(d.distance(Point(p.x, p.y)) < 45 for d in done):
            continue
        at = Point(p.x, p.y)
        near = [b for b in roofs if b.poly.distance(at) < 45]
        shop = min((b for b in w.buildings if b.use == "fuel" and b.poly.distance(at) < 50), key=lambda b: b.poly.distance(at), default=None)
        number = int(abs(p.x) * 3 + abs(p.y) * 5)
        if near:
            canopy = max(near, key=lambda b: b.poly.area - 12 * b.poly.distance(at))
            more = [b for b in near if b is not canopy and b.poly.distance(canopy.poly) < 30 and b.poly.area > 90]
        elif shop is not None:
            line = lines[tree.nearest(shop.poly)]
            c = np.array(shop.poly.centroid.coords[0])
            q = line.interpolate(line.project(Point(c)))
            n = np.array((q.x, q.y)) - c
            n = n / max(np.hypot(*n), 1e-6)
            u = np.array((n[1], -n[0]))
            reach = float(((np.asarray(shop.poly.exterior.coords)[:, :2] - c) @ n).max())
            canopy, more = None, []
            for long, wide in ((16.0, 8.5), (11.0, 7.5), (8.0, 6.0)):
                for gap in (7.0, 5.0, 10.0):
                    m = c + n * (reach + gap + wide / 2)
                    shape = Polygon([m + u * a * long / 2 + n * b * wide / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    if free(shape, 3.0):
                        canopy = Building(f"fuel{number}", orient(shape, 1.0), 5.4, 1, "industrial", True, cls="roof", known=True, special="canopy")
                        w.buildings.append(canopy)
                        break
                if canopy:
                    break
            if canopy is None:
                continue
        else:
            continue
        paint = FUEL_PAINT[number % len(FUEL_PAINT)]
        ground = [canopy.poly]
        for b in (canopy, *more):
            b.use, b.facade_color, b.height = "fuel", paint, float(np.clip(b.height, 4.9, 6.5))
            for x, y, yaw in islands(b.poly)[1]:
                w.pumps.append((PUMPS[number % len(PUMPS)], x, y, yaw))
            ground.append(b.poly)
        yard = shapely.union_all(ground).buffer(8.0, join_style="mitre")
        if shop is not None and shop.poly.distance(canopy.poly) < 30:
            yard = shapely.union_all([yard, *(shapely.shortest_line(shop.poly, canopy.poly).buffer(9.0),)])
        w.forecourts.append(yard)
        done.append(canopy.poly.centroid)
        line = lines[tree.nearest(canopy.poly)]              # the price sign: at the kerb, square to the street
        half = streets[tree.nearest(canopy.poly)].width / 2
        t = line.project(canopy.poly.centroid)
        for off in (14, -14, 20, -20, 8, -8, 26, -26):
            q, r = line.interpolate(np.clip(t + off, 0, line.length)), line.interpolate(np.clip(t + off + 1, 0, line.length))
            d = np.array((r.x - q.x, r.y - q.y))
            if np.hypot(*d) < 0.1:
                continue
            d = d / np.hypot(*d)
            n = np.array((-d[1], d[0]))
            if (np.array(canopy.poly.centroid.coords[0]) - (q.x, q.y)) @ n < 0:
                n = -n
            spot = np.array((q.x, q.y)) + n * (half + 4.2)
            if free(Point(spot).buffer(1.0)):
                w.structures.append(Structure("price_sign", *spot, 1.1, 6.0, math.atan2(d[1], d[0]), paint))
                w.obstacles.append(Point(spot).buffer(0.8))
                break


def islands(poly: Polygon):
    """Pump islands under a canopy: ([(corner ring)], [(x, y, yaw) of the pumps], [posts])."""
    c, u, v, long, wide = axes(poly)
    columns, rows = max(1, round((long - 1.0) / 7.2)), 1 if wide < 11 else 2 if wide < 24 else 3
    rings, pumps, posts = [], [], []
    for i in range(columns):
        for j in range(rows):
            m = c + u * long * ((i + 0.5) / columns - 0.5) + v * wide * ((j + 0.5) / rows - 0.5)
            reach = min(2.1, wide / rows / 2 - 1.0)
            if reach < 0.9 or not poly.contains(Point(m)):
                continue
            rings.append(np.array([m - u * 0.55 - v * reach, m + u * 0.55 - v * reach, m + u * 0.55 + v * reach, m - u * 0.55 + v * reach]))
            yaw = math.atan2(u[1], u[0]) + math.pi / 2      # the two fronts of a pump face the cars beside the island
            for s in (-0.62, 0.62) if reach > 1.6 else (0.5,):
                pumps.append((*(m + v * s * reach), yaw))
            posts.append(m if reach > 1.6 else m - v * reach * 0.5)
    return rings, pumps, posts


# ---------------------------------------------------------------- modelling

def lathe(sink: Sink, mat, x, y, profile, n=12, collide=None, turn=0.0):
    """Surface of revolution from (radius, height) pairs, bottom to top."""
    a = turn + np.arange(n + 1) * math.tau / n
    ring = np.column_stack((np.cos(a), np.sin(a)))
    run = 0.0
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        up = math.hypot(r1 - r0, z1 - z0)
        for k in range(n):
            s0, s1 = k * math.tau / n * max(r0, r1), (k + 1) * math.tau / n * max(r0, r1)
            p = [(x + ring[k, 0] * r0, y + ring[k, 1] * r0, z0), (x + ring[k + 1, 0] * r0, y + ring[k + 1, 1] * r0, z0),
                 (x + ring[k + 1, 0] * r1, y + ring[k + 1, 1] * r1, z1), (x + ring[k, 0] * r1, y + ring[k, 1] * r1, z1)]
            t = [(s0, -run), (s1, -run), (s1, -run - up), (s0, -run - up)]
            if r1 < 1e-6:
                p, t = p[:3], t[:3]
            elif r0 < 1e-6:
                p, t = [p[0], p[2], p[3]], [t[0], t[2], t[3]]
            sink.face(mat, p, t, collide)
        run += up


def beam(sink: Sink, mat, p, q, r, collide=None):
    """Square bar between two points in space."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    ln = float(np.linalg.norm(d))
    if ln < 1e-6:
        return
    d /= ln
    s = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
    s /= np.linalg.norm(s)
    t = np.cross(d, s)
    c = [s * r + t * r, -s * r + t * r, -s * r - t * r, s * r - t * r]
    for a, b in zip(c, c[1:] + c[:1]):
        sink.face(mat, [p + b, p + a, q + a, q + b], [(0, 0), (2 * r, 0), (2 * r, -ln), (0, -ln)], collide)


def _rings(poly):
    poly = orient(poly, 1.0)
    return [np.asarray(r.coords)[:-1, :2] for r in (poly.exterior, *poly.interiors)]


def _slab(sink, poly, z0, z1, side, top, bottom, collide):
    for ring in _rings(poly):
        for a, b in zip(ring, np.roll(ring, -1, 0)):
            if np.hypot(*(b - a)) > 0.03:
                f = Frame(sink, a, b, z0)
                f.front(side, 0, 0, f.length, z1 - z0, collide=collide)
    flat_face(sink, top, poly, z1, collide)
    flat_face(sink, bottom, poly, z0, collide, up=False)


def draw(sink: Sink, w: World, b: Building, detail: bool) -> None:
    poly = orient(b.poly.simplify(0.25), 1.0)
    if poly.is_empty or poly.geom_type != "Polygon":
        return
    xy = shapely.get_coordinates(shapely.segmentize(poly, 5.0))
    ground = w.height(*xy.T)
    {"canopy": _canopy, "tank": _tank, "greenhouse": _greenhouse, "carpark": _carpark, "stadium": _stadium, "stand": _stand, "ger": _ger}[b.special](
        sink, w, b, poly, float(ground.min()), float(ground.max()), detail)


def _canopy(sink, w, b, poly, lo, hi, detail):
    solid = None if detail else "METAL_SOLID_MEDIUM"
    fuel = b.use == "fuel"
    thick = 0.95 if fuel else 0.22
    c, u, v, long, wide = axes(poly)
    top = float(np.median(w.height(*np.asarray(poly.exterior.coords)[:, :2].T))) + b.height
    top = max(top, hi + (4.6 if fuel else 2.6))
    for o in w.buildings:                                    # clear of the seats below
        if o.special == "stand" and o.poly.intersects(poly):
            top = max(top, hi + max(3.0, min(o.height, axes(o.poly)[4] * 0.75 + 2)) + 2.6)
    under = top - thick
    if fuel:
        _slab(sink, poly, under, top, "b_t_white", "b_r_flat_light", "b_t_white", solid)
        ring = _rings(poly)[0]
        out = offset_ok(ring, 0.03)
        if detail and out is not None:
            ring_box(sink, b.facade_color or "b_t_red", ring, out, under + 0.22, top - 0.2, "ftb")
        rings, pumps, posts = islands(poly)
        for r in rings:
            z = float(np.max(w.surface(*r.T)))
            low = float(np.min(w.surface(*r.T))) - 0.2
            for p, q in zip(r, np.roll(r, -1, 0)):
                f = Frame(sink, p, q, low)
                f.front("b_t_concrete", 0, 0, f.length, z + 0.14 - low, collide=solid)
            sink.face("b_t_concrete", [(*p, z + 0.14) for p in r], [tuple(p) for p in r], solid)
        if detail:                                           # lights set into the ceiling
            for p in posts:
                for s in (-2.4, 2.4):
                    q = p + u * s
                    if poly.buffer(-0.6).contains(Point(q)):
                        corner = [q + u * a * 0.4 + v * e * 0.4 for a, e in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
                        sink.face("b_lamp", [(*k, under - 0.02) for k in corner], [(0, 0), (0, 1), (1, 1), (1, 0)])
        size = 0.2
    else:
        roof = "b_r_seam_grey" if poly.area > 20 else "b_t_dark"
        _slab(sink, poly, under, top, "b_t_dark" if b.cls != "carport" else "b_t_white", roof, "b_t_grey", solid)
        inner, posts, size = poly.buffer(-min(0.45, wide / 6), join_style="mitre"), [], 0.09 if poly.area < 120 else 0.16
        for g in shapely.get_parts(inner):
            if g.geom_type != "Polygon" or g.is_empty:
                continue
            k = np.asarray(g.exterior.simplify(0.6).coords)[:-1, :2]
            for p, q in zip(k, np.roll(k, -1, 0)):
                steps = max(1, round(float(np.hypot(*(q - p))) / 5.5))
                posts += [p + (q - p) * t / steps for t in range(steps)]
        if wide > 16:
            posts += [q for i in range(-int(long / 18), int(long / 18) + 1) for j in range(-int(wide / 18), int(wide / 18) + 1)
                      if inner.contains(Point(q := c + u * i * 9 + v * j * 9))]
    ways = [(LineString(r.line), r.width / 2) for r in w.roads if r.drivable and not r.tunnel and not r.bridge and len(r.line) > 1 and LineString(r.line).distance(poly) < 6]
    kept: list = []
    others = shapely.union_all([o.poly.minimum_rotated_rectangle if o.special == "stand" else o.poly for o in w.buildings if o is not b and o.special != "canopy" and o.poly.distance(poly) < 1.0] or [Polygon()])
    for p in posts:                                          # none in a street, and none through the building below
        if others.distance(Point(p)) < 0.3:
            continue
        if any(g.distance(Point(p)) < h * 0.8 for g, h in ways) or any(np.hypot(*(p - q)) < 1.6 for q in kept):
            continue
        kept.append(p)
        low = float(w.surface(*p)) - 0.3
        corner = [p + u * a * size + v * e * size for a, e in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            f = Frame(sink, corner[i], corner[(i + 1) % 4], low)
            f.front("b_t_white" if fuel else "b_t_grey", 0, 0, f.length, under - low, collide=solid)


def _tank(sink, w, b, poly, lo, hi, detail):
    solid = None if detail else "METAL_SOLID_MEDIUM"
    c = poly.centroid
    r, h, n = math.sqrt(poly.area / math.pi), b.height, 20 if detail else 12
    z = lo - 0.4
    tall = b.cls == "silo" or h > 2.4 * r
    skin = ("b_w_metal_white", "b_w_metal_grey", "b_w_concrete_light")[int(abs(c.x) + abs(c.y)) % 3] if tall else "b_t_white"
    top = hi + h
    cap = min(r * (0.55 if tall else 0.16), 3.0)
    lathe(sink, skin, c.x, c.y, [(r, z), (r, top - cap)], n, solid)
    lathe(sink, "b_r_seam_grey" if tall else "b_t_white", c.x, c.y, [(r + 0.05, top - cap), (r * 0.55, top - cap * 0.35), (0.0, top)], n, solid)
    if not detail:
        return
    for k in range(1, max(2, int((top - z) / 2.6))):
        level = z + k * 2.6
        if level < top - cap - 0.3:
            lathe(sink, "b_t_grey", c.x, c.y, [(r + 0.01, level - 0.04), (r + 0.06, level), (r + 0.01, level + 0.04)], n)
    a, out = 0.6, np.array((math.cos(0.6), math.sin(0.6)))
    side = np.array((-out[1], out[0]))
    for s in (-0.25, 0.25):                                  # ladder
        p = np.array((c.x, c.y)) + out * (r + 0.18) + side * s
        beam(sink, "b_t_steel", (*p, hi), (*p, top - cap + 0.9), 0.03)
    for k in range(int((top - cap - hi) / 0.35)):
        p = np.array((c.x, c.y)) + out * (r + 0.18)
        beam(sink, "b_t_steel", (*(p - side * 0.25), hi + 0.35 * (k + 1)), (*(p + side * 0.25), hi + 0.35 * (k + 1)), 0.015)
    for i in range(n):                                       # railing around the roof
        p, q = ((c.x + math.cos(t) * r * 0.98, c.y + math.sin(t) * r * 0.98) for t in (i * math.tau / n, (i + 1) * math.tau / n))
        beam(sink, "b_t_steel", (*p, top - cap), (*p, top - cap + 1.0), 0.025)
        beam(sink, "b_t_steel", (*p, top - cap + 1.0), (*q, top - cap + 1.0), 0.025)


def _greenhouse(sink, w, b, poly, lo, hi, detail):
    solid = None if detail else "GLASS_SHOOT_THROUGH"
    c, u, v, long, wide = axes(poly)
    if poly.area < 0.7 * long * wide:                        # an odd outline: a glass box
        _slab(sink, poly, lo - 0.3, hi + b.height, "b_w_glass_house", "b_w_glass_house", "b_t_white", solid)
        return
    spans = max(1, round(wide / 7.5))
    step, eave = wide / spans, hi + max(2.1, b.height - 1.3)
    ridge = eave + step * 0.24
    at = lambda s, t: c + u * s + v * t
    a0, a1 = -long / 2, long / 2
    for p, q in ((at(a0, -wide / 2), at(a1, -wide / 2)), (at(a1, wide / 2), at(a0, wide / 2))):
        f = Frame(sink, p, q, lo - 0.3)
        f.front("b_t_concrete", 0, 0, f.length, hi - lo + 0.7, 0.03, collide=solid)
        f.front("b_w_glass_house", 0, 0, f.length, eave - lo + 0.3, collide=solid)
    for i in range(spans):
        t0, t1 = -wide / 2 + i * step, -wide / 2 + (i + 1) * step
        for s, p, q in ((a1, t0, t1), (a0, t1, t0)):
            f = Frame(sink, at(s, p), at(s, q), 0.0)
            f.wall("b_w_glass_house", [(0, lo - 0.3), (step, lo - 0.3), (step, eave), (step / 2, ridge), (0, eave)], collide=solid)
            f.front("b_t_concrete", 0, lo - 0.3, step, hi + 0.4, 0.03, collide=solid)
            if detail and i == spans // 2:
                f.front("b_door", step / 2 - 0.9, hi, step / 2, hi + 2.1, 0.04, cell("b_door", 1, 1))
                f.front("b_door", step / 2, hi, step / 2 + 0.9, hi + 2.1, 0.04, cell("b_door", 1, 1))
        run = math.hypot(step / 2, ridge - eave)
        m = (t0 + t1) / 2
        sink.face("b_w_glass_house", [(*at(a0, t0), eave), (*at(a1, t0), eave), (*at(a1, m), ridge), (*at(a0, m), ridge)], [(0, 0), (long, 0), (long, -run), (0, -run)], solid)
        sink.face("b_w_glass_house", [(*at(a1, t1), eave), (*at(a0, t1), eave), (*at(a0, m), ridge), (*at(a1, m), ridge)], [(0, 0), (long, 0), (long, -run), (0, -run)], solid)
        if detail:
            beam(sink, "b_t_white", (*at(a0, m), ridge), (*at(a1, m), ridge), 0.06)


def _carpark(sink, w, b, poly, lo, hi, detail):
    """Open parking decks: slabs, parapets, columns and stair towers."""
    solid = None if detail else "CONCRETE"
    levels = max(2, round(b.height / 3.1))
    c, u, v, long, wide = axes(poly)
    ring = _rings(poly)[0]
    inner = offset_ok(ring, -0.18)
    base = hi + 0.05
    _slab(sink, poly, lo - 0.4, base, "b_t_concrete", "b_r_flat_grey", "b_t_concrete", solid)
    for k in range(1, levels):
        z = base + k * 3.1
        flat_face(sink, "b_r_flat_grey", poly, z, solid)
        flat_face(sink, "b_t_concrete", poly, z - 0.35, solid, up=False)
        for r in _rings(poly):
            for p, q in zip(r, np.roll(r, -1, 0)):
                if np.hypot(*(q - p)) < 0.05:
                    continue
                f = Frame(sink, p, q, z)
                f.front("b_w_concrete_light", 0, -0.5, f.length, 1.0, collide=solid)
                f.quad("b_w_concrete_light", (f.length, 0, -0.18), (0, 0, -0.18), (0, 1.0, -0.18), (f.length, 1.0, -0.18), None, solid)
                f.quad("b_t_concrete", (0, 1.0, 0), (f.length, 1.0, 0), (f.length, 1.0, -0.18), (0, 1.0, -0.18), None, solid)
    top, posts = base + (levels - 1) * 3.1, []
    hull = poly.buffer(-0.5, join_style="mitre")
    for g in shapely.get_parts(hull):
        if g.geom_type != "Polygon" or g.is_empty:
            continue
        k = np.asarray(g.exterior.simplify(0.6).coords)[:-1, :2]
        for p, q in zip(k, np.roll(k, -1, 0)):
            steps = max(1, round(float(np.hypot(*(q - p))) / 7.8))
            posts += [p + (q - p) * t / steps for t in range(steps)]
    posts += [q for i in range(-int(long / 16) - 1, int(long / 16) + 2) for j in range(-int(wide / 32) - 1, int(wide / 32) + 2)
              if hull.buffer(-3).contains(Point(q := c + u * i * 7.8 + v * j * 16.0))]
    for p in posts:
        corner = [p + u * s * 0.28 + v * t * 0.28 for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            f = Frame(sink, corner[i], corner[(i + 1) % 4], base)
            f.front("b_t_concrete", 0, 0, f.length, top - base, collide=solid)
    corners = sorted((np.asarray(p) for p in ring), key=lambda p: -abs((p - c) @ u) - abs((p - c) @ v))
    for p in (corners[0], max(corners, key=lambda q: np.hypot(*(q - corners[0]))))[:1 if poly.area < 900 else 2]:
        m = p - u * math.copysign(2.0, (p - c) @ u) - v * math.copysign(2.9, (p - c) @ v)
        box = np.array([m + u * s * 2.05 + v * t * 2.95 for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        for i in range(4):
            f = Frame(sink, box[i], box[(i + 1) % 4], base)
            high = top - base + 2.9
            f.front("b_w_brick_brown" if int(abs(c[0])) % 2 else "b_w_concrete_dark", 0, lo - base - 0.4, f.length, high, collide=solid)
            if detail:
                f.front("b_w_glass_blue", f.length / 2 - 0.7, 2.7, f.length / 2 + 0.7, high - 0.5, 0.03, (0, 0, 0.5, levels / 2))
                f.front("b_door", f.length / 2 - 0.5, 0.02, f.length / 2 + 0.5, 2.15, 0.03, cell("b_door", 4, 1))
        flat_face(sink, "b_r_flat_grey", Polygon(box), top + 2.9, solid)
    if detail:                                               # bays on the roof
        for side in (-1, 1):
            for i in range(int(long / 2.7)):
                s = -long / 2 + 1.5 + i * 2.7
                q = [c + u * (s + a) + v * side * (wide / 2 - d) for a, d in ((-0.05, 0.6), (0.05, 0.6), (0.05, 5.4), (-0.05, 5.4))]
                if hull.contains(Polygon(q)):
                    q = q if side < 0 else q[::-1]
                    sink.face("b_t_white", [(*p, top + 0.015) for p in q], [(0, 0), (0.1, 0), (0.1, 1), (0, 1)])


def _tiers(sink, rows, z, solid):
    """Seating: [(band polygon, front line, height)], every band one flat step with its riser."""
    for k, (band, front, h) in enumerate(rows):
        seat = "b_t_blue" if k % 6 < 5 else "b_t_concrete"
        for g in shapely.get_parts(band):
            if g.geom_type == "Polygon" and g.area > 0.2:
                flat_face(sink, seat, g, z + h, solid)
        for ln in shapely.get_parts(front):
            q = shapely.get_coordinates(ln)
            for a, e in zip(q[:-1], q[1:]):
                if np.hypot(*(e - a)) > 0.05:
                    f = Frame(sink, a, e, z)
                    f.front("b_t_concrete", 0, rows[k - 1][2] if k else -1.0, f.length, h, collide=solid)


def _stadium(sink, w, b, poly, lo, hi, detail):
    """Rows of seats rising from the field to an outer wall."""
    solid = None if detail else "CONCRETE"
    pitches = [a.poly for a in w.areas if a.cls in ("pitch", "track", "stadium")]
    field = _arena(b, pitches)
    z, h = lo, max(b.height, 6.0) + hi - lo
    outer = Polygon(poly.exterior)
    deep = max(4.0, 2 * outer.area / (outer.length + field.length) - 2 * field.area / (outer.length + field.length))
    n = int(np.clip(deep / (1.7 if detail else 3.4), 3, 28))
    step, rows = deep / n, []
    for k in range(n):
        inside = field.buffer(k * step, quad_segs=3).simplify(0.15)
        band = outer.intersection(field.buffer((k + 1) * step if k < n - 1 else 500.0, quad_segs=3).simplify(0.15)).difference(inside)
        front = orient(inside, -1.0).exterior.intersection(outer) if inside.geom_type == "Polygon" else inside.boundary
        rows.append((band, shapely.line_merge(front) if front.geom_type != "LineString" else front, 1.6 + (h - 2.6) * ((k + 1) / n) ** 1.15))
    _tiers(sink, rows, z, solid)
    ring = _rings(outer)[0]
    for p, q in zip(ring, np.roll(ring, -1, 0)):
        if np.hypot(*(q - p)) < 0.05:
            continue
        f = Frame(sink, p, q, z)
        f.front("b_w_concrete_light", 0, -0.6, f.length, h, collide=solid)
        f.quad("b_w_concrete_light", (f.length, 0, -0.3), (0, 0, -0.3), (0, h, -0.3), (f.length, h, -0.3), None, solid)
        f.quad("b_t_concrete", (0, h, 0), (f.length, h, 0), (f.length, h, -0.3), (0, h, -0.3), None, solid)
        if detail:
            m = max(1, round(f.length / 6.5))
            for i in range(m):
                s = f.length * (i + 0.5) / m
                f.box("b_t_grey", s - 0.25, -0.6, 0, s + 0.25, h, 0.6, "flrt")
                if f.length / m > 4 and h > 6:
                    f.front("b_w_glass_blue", s + 0.8, 3.6, s + f.length / m - 1.2, h - 1.2, 0.03, (0, 0, 1, max(1, round((h - 5) / 7))))


def _bleachers(sink, w, b, poly, lo, hi, detail):
    """Rows of aluminium benches on a steel frame, open below: a walk along the front, stairs at its ends, rails, a room for the press."""
    solid, st = None if detail else "METAL_SOLID_MEDIUM", b.stand
    c, u, v, long, wide = axes(poly)
    if abs(np.dot(st.way, u)) > abs(np.dot(st.way, v)):      # a short one that is deeper than long
        u, v, long, wide = v, -u, wide, long
    if np.dot(st.way, v) > 0:                                # v leads up the stand, away from the field
        u, v = -u, -v
    a, z = long / 2, float(np.median(w.height(*np.asarray(poly.exterior.coords)[:, :2].T)))
    at = lambda s, t, h: (*(c + u * s + v * (t - wide / 2)), z + h)
    walk = min(1.4, wide * 0.25)
    n = max(3, round((wide - walk) / 0.76))
    deep, rise, foot = (wide - walk) / n, (st.back - st.front) / n, lo - z - 0.3

    def flat(mat, s0, t0, s1, t1, h0, h1, up=True, hit=None):
        q = [at(s0, t0, h0), at(s1, t0, h0), at(s1, t1, h1), at(s0, t1, h1)]
        tex = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
        sink.face(mat, q if up else q[::-1], tex if up else tex[::-1], hit)
    flat("b_t_steel", -a, 0, a, walk, st.front, st.front, hit=solid)
    flat("b_t_grey", -a, 0, a, walk, st.front - 0.06, st.front - 0.06, False)
    flat("b_t_grey", -a, walk, a, wide, st.front - 0.06, st.back - 0.12, False)
    front = Frame(sink, at(-a, 0, 0)[:2], at(a, 0, 0)[:2], z)
    front.box("b_t_grey", 0, st.front - 0.25, -0.05, long, st.front, 0.02, "fkb", solid)
    aisles = np.linspace(-a, a, max(2, round(long / 11)) + 1)[1:-1] if long > 14 else np.array([0.0])
    if detail:
        cuts = [-a, *(x for s in aisles for x in (s - 0.6, s + 0.6)), a]
        for k in range(n):
            t, h = walk + deep * k, st.front + rise * (k + 1)
            Frame(sink, at(-a, t, 0)[:2], at(a, t, 0)[:2], z).front("b_t_grey", 0, h - rise, long, h)
            flat("b_t_steel", -a, t, a, t + deep, h, h)
            for s0, s1 in zip(cuts[::2], cuts[1::2]):        # benches, and steps in the aisles between them
                f = Frame(sink, at(s0 + 0.03, t + deep - 0.3, 0)[:2], at(s1 - 0.03, t + deep - 0.3, 0)[:2], z)
                f.box("b_t_white", 0, h + 0.38, -0.27, f.length, h + 0.43, 0, "ft")
            for s in aisles:
                f = Frame(sink, at(s - 0.6, t, 0)[:2], at(s + 0.6, t, 0)[:2], z)
                f.box("b_t_steel", 0, h - rise, -0.02, 1.2, h - rise / 2, 0.3, "flrt")
                f.front("b_t_yellow", 0, h - 0.05, 1.2, h, 0.012)
    else:
        flat("b_t_steel", -a, walk, a, wide, st.front + rise * 0.6, st.back + rise * 0.1, hit=solid)
    # frame
    for i in range(m := max(2, round(long / (5.5 if detail else 11))) + 1):
        s = -a + 0.15 + (long - 0.3) * i / (m - 1)
        legs = [(t, st.front if t < walk else st.front + (st.back - st.front) * (t - walk) / (wide - walk)) for t in np.linspace(0.15, wide - 0.15, max(2, round(wide / 3.6)) + 1)]
        for t, h in legs:
            beam(sink, "b_t_grey", at(s, t, foot), at(s, t, h - 0.1), 0.06, solid)
        if detail:
            for (t0, h0), (t1, h1) in zip(legs, legs[1:]):
                beam(sink, "b_t_grey", at(s, t0, 0.1), at(s, t1, h1 - 0.2), 0.03)
    # rails: along the front with gaps at nothing but its ends, up both sides, along the back
    top = [(-a, walk, st.front), (-a, wide, st.back), (a, wide, st.back), (a, walk, st.front)]
    runs = [((-a, 0.05, st.front), (a, 0.05, st.front))] if st.front > 0.55 else []
    for p, q in [*runs, *zip(top, top[1:])]:
        for h in (0.55, 1.08):
            beam(sink, "b_t_steel", at(p[0], p[1], p[2] + h), at(q[0], q[1], q[2] + h), 0.03, solid)
        if detail:
            ln = math.hypot(q[0] - p[0], q[1] - p[1])
            for r in np.linspace(0, 1, max(1, round(ln / 2.4)) + 1):
                x = [i + (j - i) * r for i, j in zip(p, q)]
                beam(sink, "b_t_steel", at(x[0], x[1], x[2] - 0.05), at(x[0], x[1], x[2] + 1.08), 0.028)
    if not detail:                                           # nobody falls through the rail at the back
        q = [at(a, wide, st.back - 0.1), at(-a, wide, st.back - 0.1), at(-a, wide, st.back + 0.5), at(a, wide, st.back + 0.5)]
        sink.face("b_t_grey", q, [(0, 0), (long, 0), (long, 0.6), (0, 0.6)], solid)
        sink.face("b_t_grey", q[::-1], [(0, 0), (long, 0), (long, 0.6), (0, 0.6)], solid)
    # stairs at both ends of the front walk
    if st.front > 0.55:
        steps = max(2, math.ceil(st.front / 0.18))
        run = steps * 0.29
        for s in (-1, 1):
            e = lambda x, t, h: at(s * (a + x), t, h)
            order = 1 if s > 0 else -1
            if detail:
                for k in range(steps):
                    h, x = st.front - st.front * (k + 1) / steps, 0.29 * k
                    q = [e(x, 0.1, h), e(x + 0.31, 0.1, h), e(x + 0.31, walk - 0.05, h), e(x, walk - 0.05, h)][::order]
                    sink.face("b_t_steel", q, [(0, 0), (0.3, 0), (0.3, 1.2), (0, 1.2)])
                    sink.face("b_t_grey", [(*p[:2], p[2] - 0.04) for p in q[::-1]], [(0, 0), (0.3, 0), (0.3, 1.2), (0, 1.2)])
            else:
                q = [e(0, 0.1, st.front), e(run, 0.1, 0), e(run, walk - 0.05, 0), e(0, walk - 0.05, st.front)][::order]
                sink.face("b_t_steel", q, [(0, 0), (run, 0), (run, 1.2), (0, 1.2)], solid)
            for t in (0.1, walk - 0.05):
                beam(sink, "b_t_grey", e(0, t, st.front - 0.1), e(run, t, -0.1), 0.06)
                beam(sink, "b_t_steel", e(0, t, st.front + 1.05), e(run, t, 0.95), 0.03, solid)
                beam(sink, "b_t_steel", e(run, t, -0.2), e(run, t, 0.95), 0.03, solid)
    if st.box and wide > 7 and long > 20:                    # it looks out over the last rows
        h, half = st.back - rise * 2 + 0.25, min(5.0, long * 0.14)
        f = Frame(sink, at(-half, wide - 2.3, 0)[:2], at(half, wide - 2.3, 0)[:2], z)
        f.box("b_w_metal_grey", 0, h, -3.0, 2 * half, h + 2.9, 0, "fklr", solid)
        f.box("b_t_navy", -0.3, h + 2.9, -3.2, 2 * half + 0.3, h + 3.1, 0.5, "fklrtb", solid)
        f.front("b_t_grey", 0, h, 2 * half, h + 0.08, 0.02)
        flat("b_t_grey", -half, wide - 2.3, half, wide + 0.7, h, h, False)
        for i in range(k := max(2, round(half))):
            w0 = 0.25 + (2 * half - 0.5) * i / k
            f.front("b_w_glass_blue", w0 + 0.05, h + 1.05, w0 + (2 * half - 0.5) / k - 0.05, h + 2.3, 0.03, (0, 0, 0.5, 0.25))
        for s in (-half + 0.1, half - 0.1):
            beam(sink, "b_t_grey", at(s, wide + 0.6, foot), at(s, wide + 0.6, h), 0.09, solid)


def _stand(sink, w, b, poly, lo, hi, detail):
    """One raked stand that looks at the closest field, with a roof when it is a big one."""
    if b.stand is not None:
        return _bleachers(sink, w, b, poly, lo, hi, detail)
    solid = None if detail else "CONCRETE"
    c, u, v, long, wide = axes(poly)
    pitches = [a.poly for a in w.areas if a.cls in ("pitch", "track", "stadium")]
    if pitches:
        at = Point(c)
        p = min(pitches, key=lambda g: g.distance(at))
        d = np.array(p.centroid.coords[0]) - c
        if d @ v > 0:
            u, v = -u, -v
    z, h, n = hi, max(3.0, min(b.height, wide * 0.75 + 2)), max(3, int(wide / (0.85 if detail else 1.9)))
    covered = any(o.special == "canopy" and o.poly.intersection(poly).area > poly.area * 0.05 for o in w.buildings)   # its roof is mapped by itself
    at2 = lambda s, t: c + u * s + v * t
    a = long / 2
    for k in range(n):
        t0, t1, top = -wide / 2 + wide * k / n, -wide / 2 + wide * (k + 1) / n, 0.6 + (h - 0.6) * (k + 1) / n * 0.8
        before = 0.6 + (h - 0.6) * k / n * 0.8 if k else lo - hi - 0.4
        f = Frame(sink, at2(-a, t0), at2(a, t0), z)
        f.front("b_t_concrete", 0, before, long, top, collide=solid)
        sink.face("b_t_blue" if k % 6 < 5 else "b_t_concrete", [(*at2(-a, t0), z + top), (*at2(a, t0), z + top), (*at2(a, t1), z + top), (*at2(-a, t1), z + top)], [(0, 0), (long, 0), (long, 1), (0, 1)], solid)
        for s, p, q in ((a, t0, t1), (-a, t1, t0)):
            Frame(sink, at2(s, p), at2(s, q), z).front("b_t_concrete", 0, lo - hi - 0.4, wide / n, top, collide=solid)
    back = Frame(sink, at2(a, wide / 2), at2(-a, wide / 2), z)
    back.front("b_w_metal_grey", 0, lo - hi - 0.4, long, h + (1.6 if b.height > 5 and not covered else 0), collide=solid)
    if b.height > 5 and not covered:
        t = z + h + 1.6
        q = [at2(-a, -wide / 2 - 0.5), at2(a, -wide / 2 - 0.5), at2(a, wide / 2), at2(-a, wide / 2)]
        sink.face("b_r_seam_grey", [(*p, t + (0.9 if i < 2 else 0.12)) for i, p in enumerate(q)], [(0, 0), (long, 0), (long, wide), (0, wide)], solid)
        sink.face("b_t_grey", [(*p, t + (0.75 if i < 2 else 0.0)) for i, p in list(enumerate(q))[::-1]], [(0, 0), (long, 0), (long, wide), (0, wide)], solid)
        for i in range(m := max(2, round(long / 8)) + 1):
            s = -a + 0.3 + (long - 0.6) * i / (m - 1)
            beam(sink, "b_t_white", (*at2(s, wide / 2 - 0.3), z), (*at2(s, wide / 2 - 0.3), t), 0.14, solid)
            beam(sink, "b_t_white", (*at2(s, wide / 2 - 0.3), t - 0.1), (*at2(s, -wide / 2), t + 0.62), 0.1, solid)


def _ger(sink, w, b, poly, lo, hi, detail):
    solid = None if detail else "CLOTH"
    c, r = poly.centroid, math.sqrt(poly.area / math.pi)
    lathe(sink, "b_t_cream", c.x, c.y, [(r, lo - 0.2), (r, hi + 1.6), (0.6, hi + 2.7), (0.0, hi + 2.8)], 14, solid)
    if detail:
        f = Frame(sink, (c.x - 0.5, c.y - r - 0.04), (c.x + 0.5, c.y - r - 0.04), hi)
        f.box("b_t_wood", -0.1, 0, -0.3, 1.1, 1.65, 0.0, "flrt")
        f.front("b_door", 0, 0, 1.0, 1.55, 0.02, cell("b_door", 0, 0))
        lathe(sink, "b_t_wood", c.x, c.y, [(r + 0.02, hi + 0.9), (r + 0.04, hi + 1.0), (r + 0.02, hi + 1.1)], 14)


# ---------------------------------------------------------------- points

def draw_point(sink: Sink, w: World, s: Structure, detail: bool) -> None:
    solid = None if detail else "METAL_SOLID_MEDIUM"
    x, y, r, h = s.x, s.y, s.r, s.height
    z = float(w.height(x, y))
    n = 16 if detail else 9
    k = s.kind
    if k in ("silo", "storage_tank"):
        circle = Building("", Point(x, y).buffer(r), h, 1, "industrial", True, cls=k)
        _tank(sink, w, circle, circle.poly, z, z, detail)
    elif k == "water_tower":
        ball = max(r, h * 0.13)
        lathe(sink, "b_t_white", x, y, [(ball * 0.55, z - 0.5), (ball * 0.3, z + 3), (ball * 0.26, z + h - 2.4 * ball), (ball * 0.75, z + h - 1.7 * ball), (ball, z + h - ball), (ball * 0.8, z + h - ball * 0.35), (0.0, z + h)], n, solid)
        if detail:
            lathe(sink, "b_t_blue", x, y, [(ball + 0.02, z + h - ball - 0.5), (ball + 0.05, z + h - ball), (ball * 0.985 + 0.02, z + h - ball + 0.5)], n)
    elif k in ("chimney", "minaret", "lighthouse", "observation_tower"):
        skin = {"chimney": "b_w_brick_red", "minaret": "b_w_stucco_cream", "lighthouse": "b_w_stucco_white"}.get(k, "b_w_stone_grey")
        lathe(sink, skin, x, y, [(r, z - 0.5), (r * 0.62, z + h * 0.86)], n, solid)
        if k == "chimney":
            lathe(sink, "b_t_white", x, y, [(r * 0.66, z + h * 0.86), (r * 0.6, z + h), (0.0, z + h - 0.01)], n, solid)
        else:
            t = z + h * 0.86
            lathe(sink, "b_t_concrete", x, y, [(r * 0.62, t - 0.4), (r * 0.95, t), (r * 0.95, t + 0.15), (0.0, t + 0.16)], n, solid)
            lathe(sink, "b_w_glass_grey" if k == "lighthouse" else skin, x, y, [(r * 0.5, t + 0.15), (r * 0.5, t + h * 0.08)], n, solid)
            lathe(sink, "b_t_red" if k == "lighthouse" else "b_t_bronze", x, y, [(r * 0.6, t + h * 0.08), (0.0, z + h + r * 0.4)], n, solid)
    elif k == "cooling_tower":
        lathe(sink, "b_w_concrete_light", x, y, [(r, z + 4), (r * 0.62, z + h * 0.72), (r * 0.68, z + h)], 24 if detail else 14, solid)
        lathe(sink, "b_t_dark", x, y, [(r * 0.98, z - 0.5), (r * 0.98, z + 4)], 14, solid)
    elif k == "wind_turbine":
        lathe(sink, "b_t_white", x, y, [(r, z - 0.5), (r * 0.5, z + h)], n, solid)
        beam(sink, "b_t_white", (x - 2.2, y, z + h + 0.8), (x + 4.6, y, z + h + 0.8), 1.3, solid)
        length = h * 0.55
        for i in range(3):
            a = math.pi / 2 + i * math.tau / 3
            tip = (x - 2.8, y + math.cos(a) * length, z + h + 0.8 + math.sin(a) * length)
            beam(sink, "b_t_white", (x - 2.8, y, z + h + 0.8), tip, 0.5)
    elif k == "price_sign":
        _price_sign(sink, w, s, z, detail, solid)
    else:                                                    # lattice masts and pylons
        _lattice(sink, s, z, detail, solid)


def _lattice(sink, s, z, detail, solid):
    u = np.array((math.cos(s.angle), math.sin(s.angle)))
    v = np.array((-u[1], u[0]))
    pylon, slim = s.kind == "power_tower", s.kind == "mobile_phone_tower"
    c, h, wide = np.array((s.x, s.y)), s.height, 0.0 if slim else s.r
    if slim:
        lathe(sink, "b_t_steel", s.x, s.y, [(0.55, z - 0.5), (0.25, z + h)], 8, solid)
    leg = lambda i, t: (*(c + (u * (1 if i in (1, 2) else -1) + v * (1 if i > 1 else -1)) * (wide * (1 - t) ** 1.2 + 0.35)), z - 0.3 + h * t)
    steps = np.linspace(0, 1, max(4, round(h / 5)) + 1)
    if not slim:
        for i in range(4):
            for t0, t1 in zip(steps[:-1], steps[1:]):
                beam(sink, "b_t_steel", leg(i, t0), leg(i, t1), 0.09, solid)
                if detail:
                    j = (i + 1) % 4
                    beam(sink, "b_t_steel", leg(i, t0), leg(j, t1), 0.045)
                    beam(sink, "b_t_steel", leg(j, t0), leg(i, t1), 0.045)
    if pylon:
        for t, reach in ((0.68, 5.5), (0.82, 4.6), (0.95, 3.4)):
            for d in (-1, 1):
                end = (*(c + v * d * reach), z + h * t)
                beam(sink, "b_t_steel", (*c, z + h * t), end, 0.08)
                beam(sink, "b_t_steel", (*c, z + h * t + 1.3), end, 0.05)
                if detail:
                    beam(sink, "b_t_bronze", end, (end[0], end[1], end[2] - 1.2), 0.08)
    else:
        for i in range(3):                                   # antennas
            a = i * math.tau / 3
            d = np.array((math.cos(a), math.sin(a)))
            for t in (0.97, 0.86):
                p = c + d * (0.9 if slim else 0.8)
                beam(sink, "b_t_white", (*p, z + h * t - 1.1), (*p, z + h * t + 1.1), 0.16)
                beam(sink, "b_t_steel", (*c, z + h * t), (*p, z + h * t), 0.05)
        beam(sink, "b_t_red", (*c, z + h), (*c, z + h + 3.0), 0.05)


def _price_sign(sink, w, s, z, detail, solid):
    d = np.array((math.cos(s.angle), math.sin(s.angle)))
    n = np.array((-d[1], d[0]))                              # the board stands square to the street, so drivers read it
    c = np.array((s.x, s.y))
    a, b = c - n * s.r, c + n * s.r
    f = Frame(sink, a, b, z)
    ln = f.length
    f.box("b_t_grey", 0.12, -0.4, -0.14, 0.34, s.height, 0.14, "fklrt", solid)
    f.box("b_t_grey", ln - 0.34, -0.4, -0.14, ln - 0.12, s.height, 0.14, "fklrt", solid)
    f.box(s.use, 0, 2.2, -0.2, ln, s.height + 0.1, 0.2, "fklrtb", solid)
    if detail:
        from . import places
        mat, row = places.sign(w, "fuel")
        back = Frame(sink, b, a, z)
        for g in (f, back):
            g.front(mat, 0.08, s.height - 0.75, ln - 0.08, s.height - 0.1, 0.215, cell(mat, 0, row))
            g.front("b_price", 0.1, 2.35, ln - 0.1, s.height - 0.95, 0.215, (0, 0, 1, 1))


def draw_wires(sinks, w: World, tiles) -> None:
    """Overhead lines between pylons, sagging, seen from both sides."""
    pylons = [s for s in w.structures if s.kind == "power_tower"]
    if not pylons:
        return
    tree = shapely.STRtree(tiles)
    for line in w.wires:
        on = sorted(((LineString(line).project(Point(s.x, s.y)), s) for s in pylons if LineString(line).distance(Point(s.x, s.y)) < 6), key=lambda q: q[0])
        for (_, a), (_, b) in zip(on[:-1], on[1:]):
            hit = tree.query(Point((a.x + b.x) / 2, (a.y + b.y) / 2), predicate="intersects")
            span = math.hypot(b.x - a.x, b.y - a.y)
            if not len(hit) or span < 5 or span > 700:
                continue
            for t, reach in ((0.68, 5.5), (0.82, 4.6), (0.95, 3.4)):
                for d in (-1, 1):
                    p, q = (np.array((s.x - math.sin(s.angle) * d * reach, s.y + math.cos(s.angle) * d * reach, float(w.height(s.x, s.y)) + s.height * t - 1.2)) for s in (a, b))
                    if (np.array((-math.sin(a.angle), math.cos(a.angle))) @ np.array((-math.sin(b.angle), math.cos(b.angle)))) < 0:
                        q = np.array((b.x + math.sin(b.angle) * d * reach, b.y - math.cos(b.angle) * d * reach, q[2]))
                    k = np.linspace(0, 1, 9)[:, None]
                    pts = p + (q - p) * k - np.array((0, 0, 1.0)) * (4 * k * (1 - k) * span * 0.03)
                    for m, e in zip(pts[:-1], pts[1:]):
                        beam(sinks[hit[0]], "b_t_black", m, e, 0.03)


def solid_footprints(w: World) -> list[Polygon]:
    """What people have to walk around: posts of canopies are thin enough to ignore, islands, tanks and masts are not."""
    out = list(getattr(w, "obstacles", ()))
    for b in w.buildings:
        if b.special == "canopy" and b.use == "fuel":
            out += [Polygon(r) for r in islands(b.poly)[0]]
    return out


