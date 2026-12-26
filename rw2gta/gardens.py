"""Back yards: which land belongs to which house, and the fences, hedges, walls, patios and beds on it.

Where a land register is open (`parcels.py`), a lot is what it says. Elsewhere every house gets a lot as a surveyor would draw it: straight
lines square to the house, halfway to the neighbours beside and behind, clear of streets, walks and drives. The part behind the house is the
back yard; if the plan leaves no room there, as on many corners, it lies beside the house. Fences follow the lot lines, end at walls, leave a
gate free, and look as is usual in the region. Mapped fences, hedges and walls (`World.barriers`) are built where they really are, and
nothing is invented beside them.
"""
from __future__ import annotations

import random
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import climate, parcels
from .shapes import Sink
from .sports import _bar, _mesh
from .styles import region
from .world import World

OFF_WALK, OFF_DRIVE = 0.9, 0.5        # a fence keeps this distance from pavements and drives
SIDE, REAR = 8.0, 20.0       # an invented yard goes on this far beside and behind a house at most
FRONT = 25.0                 # a front garden is no deeper
ESTATE = 2500.0              # square metres; of larger lots only the land near the house is fenced
SHED = 70.0                  # smaller buildings may stand in a yard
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


class Site:
    """A house in its own directions: s runs along the front wall, d from that wall to the back."""

    def __init__(self, house, a, b, turn: float = 0.0):
        u = (b - a) / max(np.hypot(*(b - a)), 0.1)
        c, s = np.cos(turn), np.sin(turn)
        self.u = np.array((c * u[0] - s * u[1], s * u[0] + c * u[1]))
        self.n, self.m = np.array((self.u[1], -self.u[0])), (a + b) / 2
        q = self.local(shapely.get_coordinates(house))
        self.s0, self.s1, self.depth = float(q[:, 0].min()), float(q[:, 0].max()), float(max(q[:, 1].max(), 1.0))
        self.house, self.start = house, 0.0
        self.box = None                                      # (s from, s to, d to) of the lot

    def local(self, xy):
        q = np.asarray(xy) - self.m
        return np.column_stack((q @ self.u, -(q @ self.n)))

    def rect(self, s0, d0, s1, d1) -> Polygon:
        return Polygon([self.m + self.u * s - self.n * d for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))])

    def beside(self, way: int) -> "Site":
        """The same house seen from its left or right wall, for lots that are wide and not deep."""
        s = self.s0 if way < 0 else self.s1
        u = -self.n * way
        p = self.m + self.u * s - self.n * self.depth / 2
        front = p - self.u * way * (self.s1 - self.s0)       # the opposite wall is the front now
        t = Site(self.house, front - u, front + u)
        if (t.n @ self.u) * way > 0:
            t = Site(self.house, front + u, front - u)
        return t


class Near:
    """The part of a large shape around a house. Cutting a yard out of all streets of a large map takes far too long."""

    STEPS = 1000.0, 200.0, 50.0                              # squares cut one out of the other, metres
    AROUND = 100.0

    def __init__(self, shape):
        self.shape, self.known = shape, {}

    def __call__(self, house):
        x, y = house.bounds[:2]
        shape = self.shape
        for step in self.STEPS:
            i, j = int(x // step), int(y // step)
            if (step, i, j) not in self.known:
                box = i * step - self.AROUND, j * step - self.AROUND, (i + 1) * step + self.AROUND, (j + 1) * step + self.AROUND
                try:
                    cut = shapely.make_valid(shapely.clip_by_rect(shape, *box))
                except shapely.errors.GEOSException:         # quick but easily upset
                    cut = shapely.intersection(shape, shapely.box(*box))
                self.known[step, i, j] = cut
                shapely.prepare(cut)
            shape = self.known[step, i, j]
        return shape


def _turns(homes) -> np.ndarray:
    """Small turns that make houses of one street exactly parallel: maps draw them a few degrees off, and lot lines are not."""
    e = [_front(p) for p in homes]
    at = np.array([(q.a + q.b) / 2 for q in e])
    angle = np.array([np.arctan2(*(q.b - q.a)[::-1]) for q in e])
    i, j = shapely.STRtree(shapely.points(at)).query(shapely.points(at), predicate="dwithin", distance=60.0)
    off = lambda a: (angle[j] - angle[i] - a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    turn = np.zeros(len(e))
    for _ in range(3):
        gap = off(turn[i] - turn[j])
        near = np.abs(gap) < np.radians(6)
        turn += np.bincount(i[near], gap[near], len(e)) / np.bincount(i[near], minlength=len(e))
    return np.clip(turn, -np.radians(7), np.radians(7))


def _largest(site: Site, fixed, shared, side: float, rear: float, slack: float = 0.0):
    """The best rectangle behind a house that holds no obstacle: (s from, s to, d to), or None.

    `fixed` are points nobody may cross. Up to `shared` points, walls of neighbours, the land is divided: each side gets half."""
    s0, s1, back = site.s0, site.s1, site.depth
    parts = [site.local(fixed)] if len(fixed) else []
    if len(shared):
        q = site.local(shared)
        q[:, 0] = np.where(q[:, 0] > s1, (q[:, 0] + s1) / 2, np.where(q[:, 0] < s0, (q[:, 0] + s0) / 2, q[:, 0]))
        q[:, 1] = np.where(q[:, 1] > back, (q[:, 1] + back) / 2 + slack, q[:, 1])
        parts.append(q)
    q = np.concatenate(parts) if parts else np.zeros((0, 2))
    q = q[(q[:, 1] > site.start) & (q[:, 1] < back + rear) & (q[:, 0] > s0 - side) & (q[:, 0] < s1 + side)]
    q = q[(q[:, 1] > back - 0.3) | (q[:, 0] <= s0 + 0.6) | (q[:, 0] >= s1 - 0.6)]        # not what overlaps the house itself
    q = q[np.argsort(q[:, 1], kind="stable")]
    best, box, left, right = 0.0, None, s0 - side, s1 + side
    for s, d in (*q.tolist(), (None, back + rear)):
        size = (right - left) * (d - back)
        if d > back and size > best:
            best, box = size, (left, right, d)
        if s is None:
            break
        if s <= s0 + 0.6:
            left = max(left, min(s, s0))
        elif s >= s1 - 0.6:
            right = min(right, max(s, s1))
        else:                                                # right behind the house: here it ends
            break
    return box


def _lay_out(w, homes, blocked, us: bool) -> list:
    """A `Site` with its lot for every home, None where there is no room."""
    edge = shapely.get_coordinates(shapely.segmentize(blocked.boundary, 1.0)) if not blocked.is_empty else np.zeros((0, 2))
    stones = shapely.STRtree(shapely.points(edge)) if len(edge) else None
    own = {id(p.b): i for i, p in enumerate(homes)}
    polys = np.array([p.b.poly for p in homes], object)
    tree = shapely.STRtree(polys)
    walls = [np.round(shapely.get_coordinates(shapely.segmentize(g.exterior, 1.0)), 2) for g in polys]
    others = [b.poly for b in w.buildings if id(b) not in own]
    keeper = tree.query_nearest(np.array(others, object), all_matches=False)[1] if others else ()
    keeper = [k if g.area < SHED else -1 for g, k in zip(others, keeper)]
    rest = shapely.STRtree(others) if others else None
    outline = [shapely.get_coordinates(shapely.segmentize(g.buffer(0.6, join_style="mitre").exterior, 1.0)) for g in others]
    turns, sites = _turns(homes), []
    nothing = np.zeros((0, 2))

    def solve(site, i, side, rear, placed, slack=0.0):
        reach = site.rect(site.s0 - 2 * side, site.start, site.s1 + 2 * side, site.depth + 2 * rear)
        near = [j for j in tree.query(reach, predicate="intersects") if j != i]
        fixed = [edge[stones.query(reach, predicate="intersects")]] if stones else []
        fixed += [outline[k] for k in rest.query(reach, predicate="intersects") if keeper[k] != i] if rest else []
        fixed += [placed[j] for j in tree.query(reach.buffer(REAR), predicate="intersects") if j != i and j in placed]
        return _largest(site, np.concatenate(fixed) if fixed else nothing, np.concatenate([walls[j] for j in near]) if near else nothing, side, rear, slack)

    placed: dict = {}
    for i, p in enumerate(homes):
        e = _front(p)
        site = Site(p.b.poly, e.a, e.b, turns[i])
        site.start = max(0.5 * site.depth, site.depth - 2.5) if us else min(0.35 * site.depth, 4.0)
        site.box = solve(site, i, SIDE, REAR, {})
        sites.append(site)
    _align(sites, tree)
    for i, site in enumerate(sites):                         # who comes later takes what is left
        if site.box is not None:
            free = solve(site, i, SIDE, REAR, placed, 1.8)
            site.box = None if free is None else (max(free[0], site.box[0]), min(free[1], site.box[1]), min(free[2], site.box[2]))
        if site.box is None or site.box[2] - site.depth < 4.0 or (site.box[1] - site.box[0]) * (site.box[2] - site.depth) < 40:
            tries = []
            for way in (-1, 1):
                t = site.beside(way)
                t.start = max(0.5 * t.depth, t.depth - 3.0)
                t.box = solve(t, i, 2.0, 12.0, placed)
                if t.box and t.box[2] - t.depth >= 5.0 and (t.box[1] - t.box[0]) * (t.box[2] - t.depth) >= 40:
                    tries.append(t)
            sites[i] = site = max(tries, key=lambda t: (t.box[1] - t.box[0]) * (t.box[2] - t.depth), default=None)
        if site is not None:
            ring = shapely.segmentize(site.rect(site.box[0], site.start, site.box[1], site.box[2]).exterior, 1.0)
            placed[i] = shapely.get_coordinates(ring)
    return sites


def _align(sites, tree) -> None:
    """Yards side by side end on one line where they nearly do."""
    for _ in range(4):
        for i, a in enumerate(sites):
            if a.box is None:
                continue
            for j in tree.query(a.rect(a.box[0] - 2, 0, a.box[1] + 2, a.depth), predicate="intersects"):
                b = sites[j]
                if j == i or b.box is None or a.n @ b.n < 0.995:
                    continue
                shift = float((a.m - b.m) @ a.n)             # b's front wall in a's depths
                if abs(b.box[2] + shift - a.box[2]) < 3.5:
                    end = max((a.box[2] + b.box[2] + shift) / 2, a.depth + 1, b.depth + shift + 1)
                    a.box, b.box = (*a.box[:2], end), (*b.box[:2], end - shift)


def _beside(geom, house):
    """The pieces of a lot that touch its house."""
    near = house.buffer(1.0)
    return unary_union([g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 6 and g.intersects(near)])


def _open(geom, wide: float):
    """Without strips narrower than `wide`, where nobody could stand between the fences."""
    return geom.buffer(-wide / 2, join_style="mitre").buffer(wide / 2, join_style="mitre", mitre_limit=2.0).intersection(geom)


def yards(w: World, homes, open_land, hard, walks, us: bool = True) -> list:
    """(site, back yard, front garden) of every home; None instead of a yard where there is no room for one."""
    blocked = unary_union([hard.buffer(OFF_DRIVE, quad_segs=2), walks.buffer(OFF_WALK, quad_segs=2)]).intersection(w.extent)
    real = parcels.lots(getattr(w, "parcels", None), [p.b.poly for p in homes], hard)
    sites, out = _lay_out(w, homes, blocked, us), []
    turns = _turns(homes)
    big = np.array([b.poly for b in w.buildings if b.poly.area >= SHED], object)
    solid = shapely.STRtree(big) if len(big) else None
    stop, green = Near(blocked), Near(open_land)

    def one(i, p, site, lot, sharing):
        e, house = _front(p), p.b.poly
        plain = Site(house, e.a, e.b, turns[i])
        plain.start = max(0.5 * plain.depth, plain.depth - 2.5) if us else min(0.35 * plain.depth, 4.0)
        square = site.rect(site.box[0], site.start, site.box[1], site.box[2]) if site is not None else Polygon()
        use = site or plain
        if lot is not None and lot.area > 1.15 * house.area:
            back = lot.intersection(plain.rect(-90, plain.start, 90, 120))
            if sharing > 1 or lot.area > ESTATE:             # a shared or huge lot: the invented yard, but only on this land
                back = square.intersection(lot)
            else:
                use = plain
                deep = _beside(_open(back.difference(stop(house)).difference(house), 4.0), house)
                if deep.is_empty or deep.difference(plain.rect(-90, 0, 90, plain.depth)).area < 30 and not square.is_empty:
                    use, back = site or plain, square.intersection(lot)
            front = lot.difference(back).intersection(plain.rect(-60, -FRONT, 60, plain.start))
        else:
            back = square
            s0, s1 = (site.box[0], site.box[1]) if site is not None and site.n @ plain.n > 0.9 else (plain.s0 - 1.5, plain.s1 + 1.5)
            front = plain.rect(s0, -FRONT, s1, plain.start).difference(back)
        back = back.difference(stop(house))
        for k in solid.query(back, predicate="intersects") if solid is not None and not back.is_empty else ():
            if big[k] is not house:
                back = back.difference(big[k].buffer(0.6, join_style="mitre"))
        back = _beside(_open(back, 4.0 if lot is not None and sharing == 1 else 2.4), house)
        front = _beside(front.intersection(green(house)), house)
        return use, None if back.is_empty or back.difference(house).area < 40 else back, front

    for i, (p, site, (lot, sharing)) in enumerate(zip(homes, sites, real)):
        try:
            out.append(one(i, p, site, lot, sharing))
        except shapely.errors.GEOSException:                 # a hopeless outline costs one yard, not the map
            e = _front(p)
            out.append((Site(p.b.poly, e.a, e.b), None, Polygon()))
    return out


def plan(w: World, open_land, hard, walks) -> dict[str, list]:
    """Lay out all gardens. Returns ground patches by material: [(shape, angle)]. Sets `w.fences` and `w.yard_gear`."""
    w.fences, w.yard_gear, out = [f for v in getattr(w, "venues", ()) for f in v.fences], [], {}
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
    walls = shapely.STRtree([b.poly for b in w.buildings])
    stops, streets, greens = Near(hard.buffer(0.35)), Near(walks.buffer(1.5)), Near(open_land)
    mapped = Near(real.buffer(2.5) if real is not None else Polygon())
    lines: list = []
    for p, (site, back, front) in zip(homes, yards(w, homes, open_land, hard, walks, where.startswith("us") or where == "oceania")):
        rnd, house = _dice(p), p.b.poly
        blocked, street, known = stops(house), streets(house), mapped(house)
        if rnd.random() < c.look[4] and c.look[4] < 1:       # a watered lawn in a dry place
            for g in (back, front):
                if g is not None and not g.is_empty:
                    out.setdefault("grass", []).append((g.intersection(greens(house)).buffer(-0.5), 0.0))
        fenced = back is not None and rnd.random() < share
        kind = rnd.choice(kinds)
        tone = p.look.wall if hasattr(p.look, "wall") else ""
        if fenced:
            near = [house, *(walls.geometries[k] for k in walls.query(back, predicate="intersects"))]
            ring = back.boundary.difference(known) if not known.is_empty else back.boundary
            ring = ring.simplify(0.3).difference(unary_union(near).buffer(0.12, join_style="mitre"))
            gate = _gate(ring, site)
            if gate is not None:
                ring = ring.difference(gate.buffer(0.6, quad_segs=2))
            lines.append((ring, kind, tone, 0.3))
        if share_front and rnd.random() < share_front and not front.is_empty:
            edge = _front_line(front, back, walls, site, blocked, street)
            if edge is not None:
                lines.append((edge.difference(known), rnd.choice(kinds_front), tone, 1.8))
        if back is not None and back.area > 60:
            _furnish(w, p, site, back, c, where, rnd, out, blocked)
    # neighbours share one fence: the first one built wins
    done: list = []
    index = shapely.STRtree([r for r, *_ in lines]) if lines else None
    for i, (ring, kind, tone, least) in enumerate(lines):
        others = [done[j] for j in index.query(ring, predicate="dwithin", distance=0.7) if j < i]
        ring = ring.difference(unary_union(others).buffer(0.7, cap_style="flat")) if others else ring
        whole = [q for q in shapely.get_parts(ring) if q.geom_type == "LineString" and q.length > 0.05]
        merged = shapely.line_merge(shapely.multilinestrings(whole)) if whole else shapely.LineString()
        kept = [q for q in shapely.get_parts(merged) if q.geom_type == "LineString" and q.length > least]
        done.append(unary_union(kept) if kept else shapely.LineString())
        w.fences += [(q, kind, tone) for q in kept]
    return out


def _front_line(front, back, walls, site, blocked, street):
    """The line around a front garden, open at paths and drives. None where the garden does not reach a pavement or street."""
    lawn = front.buffer(-0.3, join_style="mitre")
    if lawn.is_empty or not lawn.intersects(street):
        return None
    ring = lawn.boundary
    hide = [walls.geometries[k].buffer(1.3) for k in walls.query(lawn, predicate="dwithin", distance=1.3)]          # not along the walls of a house
    if back is not None:
        hide.append(back.buffer(0.7))
    ring = ring.difference(unary_union(hide) if hide else Polygon()).difference(site.rect(-90, site.start - 0.8, 90, site.start + 0.8))
    before = ring.intersection(street)
    ring = ring.difference(blocked)
    if before.length - ring.intersection(street).length < 1.0 and before.length > 2.5:       # no path leads through: a gate before the door
        gap = shapely.shortest_line(before, Point(site.m)).coords[0]
        ring = ring.difference(Point(gap).buffer(0.6, quad_segs=2))
    return ring


def _gate(ring, site):
    """The middle of the stretch that closes the gap beside the house."""
    line = site.rect(-60, site.start - 0.4, 60, site.start + 0.4)
    parts = [g for g in shapely.get_parts(ring.intersection(line)) if g.length > 2.0]
    return max(parts, key=lambda g: g.length).interpolate(0.5, normalized=True) if parts else None


def _mapped(w: World, hard):
    """Fences, hedges and walls that somebody drew. Returns them as one line."""
    all_ = []
    houses = unary_union([b.poly for b in w.buildings]).buffer(0.2) if w.buildings else Polygon()
    road = w.extent.intersection(hard)
    over = [LineString(r.line).buffer(r.width / 2 + 1.5) for r in (*w.roads, *getattr(w, "rails", ())) if r.bridge and len(r.line) > 1]
    over = unary_union(over) if over else Polygon()
    for line, cls, tags in getattr(w, "barriers", ()):
        if tags.get("location") == "bridge" or line.intersection(over).length > 0.6 * line.length:
            continue                                         # the railing of a bridge, not a fence below it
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


def _furnish(w, p, site, back, c, where, rnd, out, blocked):
    """A patio at the back wall with something on it, sometimes a bed of vegetables."""
    u, n, depth, length = site.u, site.n, site.depth, site.s1 - site.s0
    middle = site.m + u * (site.s0 + site.s1) / 2 - n * depth
    turn = float(np.arctan2(u[1], u[0]))
    at = lambda s, d: middle + u * s - n * d
    rect = lambda s0, d0, s1, d1: Polygon([at(s0, d0), at(s1, d0), at(s1, d1), at(s0, d1)])
    inner = back.buffer(-0.5)
    if inner.is_empty:
        return
    wide, deep = rnd.uniform(3.6, 5.6), rnd.uniform(2.8, 3.8)
    reach = max(length / 2 - wide / 2, 0.5)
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
        spot = at(-length / 2 - 0.9, -depth / 2)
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
