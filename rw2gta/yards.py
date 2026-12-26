"""What belongs to a house: which small buildings are garages, where doors go, and the drives and paths to them.

Doors and pavement are decided together, so that every drive ends at a garage door and every garden
path at a front door. `outbuildings` runs before the buildings are designed, `pave` after.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from . import plans
from .elevations import GARAGE, _split
from .world import STREETS, World

BEHIND = 22.0                # an outbuilding stands at most this far from its house
CAR = 17.0                   # floor area a car needs
DRIVE = {GARAGE[0]: 3.0, GARAGE[1]: 5.0}     # width of the drive in front of each door
TURN = 6.0                   # room to swing around the corner of a house
FLATS = {"apartments", "residential", "dormitory", "terrace"}
EMPTY = Polygon()


class Ways:
    """Finds clear strips from a door to the nearest carriageway."""

    def __init__(self, w: World):
        self.w = w
        ways = [r for r in w.roads if r.drivable and not r.bridge and not r.tunnel and len(r.line) > 1 and r.subclass not in ("parking_aisle", "driveway")]
        self.lines, self.half = [LineString(r.line) for r in ways], [r.width / 2 for r in ways]
        self.street = [r.cls in STREETS for r in ways]
        self.roads = shapely.STRtree(self.lines)
        self.polys = [b.poly for b in w.buildings]
        self.houses = shapely.STRtree(self.polys)

    def shared(self, b) -> bool:
        """Flats and rows of homes on a private road: they park along it, not on a drive of their own."""
        return b.cls in FLATS or b.poly.area > 330 and any(not self.street[i] for i in self.roads.query(b.poly, predicate="dwithin", distance=45.0))

    def clear(self, shape, me) -> bool:
        return not any(i not in me for i in self.houses.query(shape.buffer(0.25), predicate="intersects"))

    def reach(self, p, n, far, streets=False) -> float | None:
        """Distance from p along the unit vector n to the first carriageway."""
        ray, best = LineString((p, p + n * far)), None
        for i in self.roads.query(ray, predicate="dwithin", distance=12.0):
            if streets and not self.street[i]:
                continue
            hit = ray.intersection(self.lines[i].buffer(self.half[i], cap_style="flat"))
            if not hit.is_empty:
                t = Point(p).distance(hit)
                best = t if best is None else min(best, t)
        return best

    def strip(self, p, n, length, width):
        side = np.array((-n[1], n[0])) * width / 2
        q = p + n * length
        return Polygon((p + side, p - side, q - side, q + side))

    def climb(self, p, q) -> float:
        a, b = (float(self.w.height(*v)) for v in (p, q))
        return abs(a - b) / max(float(np.hypot(*(q - p))), 1.0)

    def drive(self, p, n, width, me, far=48.0):
        """Cheapest drive from a door at p facing n, straight or once around a corner: (cost, polygon)."""
        side, best = np.array((-n[1], n[0])), None
        for u in np.arange(-10.0, 10.1, 1.0):
            q = p + n * (TURN if u else 0.0) + side * u
            t = self.reach(q, n, far)
            if t is None or t < 1.0:
                continue
            cost = t + 2.5 * abs(u)
            if best is not None and cost >= best[0]:
                continue
            way = self.strip(q - n * 0.2, n, t + 0.8, width if not u else 3.0)
            if u:
                way = way.union(MultiPoint([p + side * width / 2, p - side * width / 2, q + side * 1.5, q - side * 1.5]).convex_hull)
            if self.clear(way, me) and self.climb(p, q + n * t) < 0.25:
                best = cost, way
        return best


def outbuildings(w: World) -> list:
    """Turn small buildings behind houses into garages or sheds. Returns the drives of the garages."""
    if hasattr(w, "garage_drives"):
        return w.garage_drives
    ways = Ways(w)
    street = [i for i, s in enumerate(ways.street) if s]
    near = shapely.STRtree([ways.lines[i] for i in street]) if street else None
    away = np.full(len(w.buildings), 99.0)
    if near is not None and w.buildings:
        hit, d = near.query_nearest(np.array(ways.polys, object), max_distance=90.0, return_distance=True, all_matches=False)
        away[hit[0]] = d
    found: dict[int, list[int]] = {}
    for i, b in enumerate(w.buildings):
        size = b.poly.area
        if b.kind not in ("house", "shed") or b.dwelling or b.parent or size > 95 or (b.kind == "house" and b.height_known and b.height > 6):
            continue
        homes = [j for j in ways.houses.query(b.poly, predicate="dwithin", distance=BEHIND)
                 if j != i and w.buildings[j].kind == "house" and ways.polys[j].area > 1.5 * size]
        if not homes:
            if b.kind == "shed" and size < 40 and not any(
                    w.buildings[j].kind == "house" for j in ways.houses.query(b.poly, predicate="dwithin", distance=40)):
                b.roof_shape, b.height = "flat", min(b.height, 3.0)      # a kiosk or a hut in a park, not a garden shed
            continue
        home = min(homes, key=lambda j: ways.polys[j].distance(b.poly))
        if b.kind == "house" and size > 62 and away[i] < away[home] + 5:
            continue                                         # a small house in the row, not a garage behind it
        b.kind, b.floors, b.height = "shed", 1, min(b.height, 4.2) if b.height_known else 3.8
        found.setdefault(home, []).append(i)
    drives = []
    for home, small in found.items():
        for i in sorted(small, key=lambda i: -ways.polys[i].area):
            got = _garage(w, ways, i, home)
            if got is not None:
                w.buildings[home].garage = True
                drives.append(got)
                break
    w.garage_drives = drives
    return drives


def _garage(w, ways, i, home):
    """Choose the wall of a garage that a car can reach, and mark it. Returns the drive."""
    b = w.buildings[i]
    if b.poly.area < CAR:
        return None
    ring = np.asarray(orient(b.poly.simplify(0.3), 1.0).exterior.coords)[:, :2]
    best = None
    for a, c in zip(ring[:-1], ring[1:]):
        ln = float(np.hypot(*(c - a)))
        if ln < GARAGE[0] + 0.7:
            continue
        n = np.array((c[1] - a[1], a[0] - c[0])) / ln
        mid = (a + c) / 2
        wide = GARAGE[ln > 5.6]
        got = ways.drive(mid, n, DRIVE[wide], (i,))
        if got and (best is None or got[0] < best[0]):
            best = *got, mid
    if best is None:
        return None
    b.front, b.garage = tuple(best[2]), True
    return best[1]


def _pick(plan) -> float:
    return zlib.crc32(plan.b.id.encode()) / 2 ** 32


def pave(w: World):
    """(drives, garden paths) of all homes. Also puts the doors of the plans where they lead."""
    drives = outbuildings(w)
    site, made = plans.all_plans(w)
    ways, paths, own = Ways(w), [], shapely.STRtree(drives)
    index = {id(b): i for i, b in enumerate(w.buildings)}
    new = []
    for plan in made:
        if plan.kind == "commercial" and not plan.raised and not plan.b.parent:
            paths += _shop_paths(ways, plan, (index[id(plan.b)],))
        if plan.kind not in ("house", "apartments", "civic") or plan.raised or plan.b.parent:
            continue
        me = (index[id(plan.b)],)
        edge = next((e for e in plan.tiers[0].edges[0] if e.front), None)
        if edge is None or edge.length < 2.4 or edge.blank > 1 or (plan.basements(edge) and plan.kind != "house"):
            continue
        ln, u = edge.length, (edge.b - edge.a) / edge.length
        n = np.array((u[1], -u[0]))
        at = lambda s, d=0.0: edge.a + u * s + n * d
        drop = lambda s: plan.z - site.height(at(s, 1.0))
        lane, taken = None, None
        if plan.kind == "house" and plan.look.garage == "yes" and not plan.b.garage and ln > 8.2 and not ways.shared(plan.b):
            wide = GARAGE[ln >= 11]
            ends = [0.5 + wide / 2, ln - 0.5 - wide / 2]
            for s in ends if _pick(plan) < 0.5 else ends[::-1]:
                t = ways.reach(at(s), n, 40.0)
                if t is None or t < 4.5 or drop(s) > 0.9:
                    continue
                way = ways.strip(at(s, -0.2), n, t + 0.8, DRIVE[wide])
                if ways.clear(way, me) and ways.climb(at(s), at(s, t)) < 0.25:
                    plan.garage, lane, taken = (s, wide), way, (s - wide / 2 - 1.0, s + wide / 2 + 1.0)
                    new.append(way)
                    break
        centres = [s for s in _split(ln, plan.look.bay, 0.4)[0] if taken is None or not taken[0] < s < taken[1]]
        if not centres:
            continue
        level = min(abs(drop(s)) for s in centres)
        centres = [s for s in centres if abs(drop(s)) < level + 0.25]
        middle = ln / 2 if plan.kind != "house" or _pick(plan) * 7 % 1 < 0.5 else ln * (_pick(plan) * 13 % 1 > 0.5)
        plan.door = min(centres, key=lambda s: abs(s - middle))
        path = _path(ways, own, drives, lane, at(plan.door), n, me, {"house": 1.3, "civic": 3.0}.get(plan.kind, 2.0))
        if path is not None:
            paths.append(path)
    return unary_union([g for g in (*drives, *new) if g.is_valid]), unary_union(paths) if paths else EMPTY


def _shop_paths(ways, plan, me) -> list:
    """Paving along the windows of a shop, where customers find the door, and a walk from there to the street."""
    found = []
    for e in plan.tiers[0].edges[0]:
        if not e.shops or e.blank > 1 or e.length < 2.6 or plan.basements(e):
            continue
        u = (e.b - e.a) / e.length
        n, middle = np.array((u[1], -u[0])), (e.a + e.b) / 2
        if abs(plan.z - ways.w.height(*(middle + n))) > 0.9:
            continue
        apron = ways.strip(middle - n * 0.1, n, 1.9, e.length)
        if not ways.clear(apron, me):
            continue
        found.append(apron)
        t = ways.reach(middle, n, 40.0)
        if t is not None and t > 2.0:
            way = ways.strip(middle + n * 1.7, n, t - 1.2, 2.0)
            if ways.clear(way, me) and ways.climb(middle, middle + n * t) < 0.3:
                found.append(way)
    return found


def _path(ways, own, drives, lane, p, n, me, width):
    """From a front door to the drive if there is one in front of the house, otherwise to the street."""
    side = np.array((-n[1], n[0]))
    q = p + n * 3.0
    beside = [lane] if lane is not None else [drives[k] for k in own.query(Point(q), predicate="dwithin", distance=11.0)]
    for d in beside:
        for way in (side, -side):
            hit = LineString((q, q + way * 14.0)).intersection(d)
            if hit.is_empty:
                continue
            end = q + way * (Point(q).distance(hit) + 0.4)
            path = LineString((p, q, end)).buffer(width / 2, cap_style="flat", join_style="mitre")
            if ways.clear(path, me):
                return path.difference(d)
    t = ways.reach(p, n, 40.0, streets=True)
    if t is None or t < 2.0:
        return None
    path = ways.strip(p - n * 0.1, n, t + 0.5, width)
    return path if ways.clear(path, me) and ways.climb(p, p + n * t) < 0.5 else None
