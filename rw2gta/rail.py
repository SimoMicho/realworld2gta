"""Railroads: tracks, platforms and the places where streets cross them.

Tracks come from the map data (`w.rails`, `Road` objects of class "rail"), with bridges and tunnels as mapped. `terrain`
levels them together with the streets, and `join` gives both a common point where they cross, so that they meet at one height.
Trams, and railroads inside a street, are two flush strips of the ground itself; everywhere else a track is a low bed of
ballast with rails on top. No trains run, so gates stand open and cars only slow down; stop lines, signs and the nodes of
the traffic are placed so that nobody waits on the rails.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

GAUGE = 1.435 + 0.07         # between the middles of the two rails
HEAD = 0.075
BED = 2.1                    # half width of the ballast
PANEL = 1.45                 # half width of the slab in a street
TOP = 0.17                   # rail above the ground
GRADE = 12.0                 # metres over which it comes down to a street
STOP = 4.4                   # stop line before the first rail
SPAN = 3.0
RAMP = 9.0                   # metres of ramp for one metre of platform
SKIP = {"monorail"}
STREETCAR = {"tram"}


# ---------------------------------------------------------------- data

def load(w, segments, places, geom) -> None:
    """Set `w.rails`, `w.platforms` and `w.stations` from the rows of the map data."""
    from .world import Road, _between, _polys, split_road
    near, w.rails, buried = w.extent.buffer(30), [], []
    for r in segments:
        cls, flags, levels = r["class"] or "unknown", r["rail_flags"] or [], r["level_rules"] or []
        line = geom(r)
        if cls in SKIP or line.length < 1 or not line.intersects(near):
            continue
        base = Road(r["id"], np.asarray(line.coords)[:, :2], "rail", 2 * BED + 0.2, 1, False, (r["names"] or {}).get("primary") or "", cls)
        cuts = sorted({float(v) for f in (*flags, *levels) for v in f["between"] or () if 0.0 < v < 1.0})
        cuts = [c for c, before in zip(cuts, [0.0, *cuts]) if (c - before) * line.length > 0.5 and (1 - c) * line.length > 0.5]
        for p, a, b in zip(split_road(base, cuts), [0.0, *cuts], [*cuts, 1.0]):
            mid = (a + b) / 2
            has = {v for f in flags if _between(f, mid) for v in f["values"]}
            p.level = next((int(v["value"]) for v in levels if v["value"] and _between(v, mid)), 0)
            p.bridge, p.tunnel = "is_bridge" in has, "is_tunnel" in has or p.level < 0 and cls == "subway"
            if has & {"is_abandoned", "is_under_construction"} or cls == "unknown" and not has & {"is_passenger", "is_freight"} and p.tunnel:
                continue
            whole = LineString(p.line).intersection(near)
            for g in shapely.get_parts(whole if whole.geom_type != "GeometryCollection" else shapely.MultiLineString()):
                if g.geom_type == "LineString" and g.length > 0.5:
                    q = Road(p.id, np.asarray(g.coords), "rail", p.width, 1, False, p.name, cls, p.bridge, p.tunnel, p.level, [])
                    (buried if q.tunnel else w.rails).append(q)
    street = [LineString(r.line).buffer(r.width / 2 + 1) for r in w.roads if r.bridge and r.drivable and len(r.line) > 1]
    street = shapely.union_all(street) if street else Polygon()
    for r in w.rails:                                        # a tram that has a bridge of its own is built like a train
        if r.subclass in STREETCAR and not (r.bridge and LineString(r.line).intersection(street).length < 0.5 * LineString(r.line).length):
            r.tags["flush"] = "yes"

    w.platforms, w.stations = [], []
    if not w.rails:
        return
    open_, deep = _tree(w.rails), _tree(buried)
    for r in places:
        g, tags = geom(r), dict(r.get("source_tags") or {})
        if r["class"] in ("railway_station", "railway_halt") and g.geom_type == "Point" and w.extent.contains(g) and open_.query(g, predicate="dwithin", distance=120).size:
            name = (r["names"] or {}).get("primary") or ""
            if not any(math.hypot(x - g.x, y - g.y) < 60 for x, y, _ in w.stations):
                w.stations.append((g.x, g.y, name))
        if r["class"] != "platform" or (r.get("level") or 0) < 0 or tags.get("location") == "underground":
            continue
        if g.geom_type.endswith("LineString"):
            g = g.buffer(1.6, cap_style="flat")
        for p in _polys(g.intersection(w.extent)) if g.geom_type.endswith("Polygon") else ():
            hit = open_.query(p, predicate="dwithin", distance=4.0)
            if len(hit):
                w.platforms.append((p, not all(w.rails[k].tags.get("flush") for k in hit)))
            elif deep is not None and len(deep.query(p, predicate="dwithin", distance=4.0)):
                w.areas = [a for a in w.areas if not (a.cls == "platform" and a.poly.equals(p))]
    own = [p for p, _ in w.platforms]
    w.areas = [a for a in w.areas if not (a.cls == "platform" and any(a.poly.intersection(p).area > 0.5 * a.poly.area for p in own))]
    _missing(w)


def _tree(rails):
    return shapely.STRtree([LineString(r.line) for r in rails]) if rails else None


def heavy(w) -> list:
    """Tracks with a bed of their own, bridges included."""
    return [r for r in getattr(w, "rails", ()) if not r.tags.get("flush") and len(r.line) > 1]


def _missing(w, long=90.0, wide=3.2) -> None:
    """A station whose platforms nobody mapped gets one on each outer side of the tracks next to it."""
    ground = [LineString(r.line) for r in heavy(w) if not r.bridge]
    if not ground:
        return
    streets = [LineString(r.line).buffer(r.width / 2 + 2) for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    solid = shapely.union_all([*streets, *(b.poly.buffer(0.3) for b in w.buildings), w.water])
    for x, y, _ in w.stations:
        c = Point(x, y)
        if any(p.distance(c) < 150 for p, _ in w.platforms):
            continue
        at = min(ground, key=c.distance)
        if at.distance(c) > 60:
            continue
        s = at.project(c)
        a, b = (np.array(at.interpolate(max(0.0, min(at.length, s + d))).coords[0]) for d in (-long / 2, long / 2))
        if np.hypot(*(b - a)) < 40:
            continue
        t = (b - a) / np.hypot(*(b - a))
        n, mid = np.array((-t[1], t[0])), (a + b) / 2
        cut = LineString((mid - 30 * n, mid + 30 * n))
        off = [float((np.array(q.coords[0]) - mid) @ n) for g in ground for q in shapely.get_parts(g.intersection(cut)) if q.geom_type == "Point"]
        off = _run(sorted([*off, 0.0]))
        rails = shapely.union_all(ground).buffer(1.7)
        for side in (off[0] - 1.7 - wide / 2, off[-1] + 1.7 + wide / 2):
            shape = LineString((a + n * side, b + n * side)).buffer(wide / 2, cap_style="flat").difference(solid).difference(rails)
            got = max(shapely.get_parts(shape), key=lambda g: g.area, default=None)
            if got is not None and got.geom_type == "Polygon" and got.area > 80:
                w.platforms.append((got, True))


def _run(values, gap=6.5):
    """The neighbours of 0 in a sorted list that follow each other closely."""
    k = values.index(0.0)
    i = j = k
    while i and values[i] - values[i - 1] < gap:
        i -= 1
    while j < len(values) - 1 and values[j + 1] - values[j] < gap:
        j += 1
    return values[i:j + 1]


def join(w) -> None:
    """Give streets and tracks that cross at the same level a common point. `terrain` then finds one height for both."""
    rails = [r for r in heavy(w) if not r.bridge]
    if not rails:
        return
    tree = _tree(rails)
    for r in w.roads:
        if not r.drivable or r.bridge or r.tunnel or len(r.line) < 2:
            continue
        line = LineString(r.line)
        for q in tree.query(line, predicate="intersects"):
            for p in shapely.get_parts(line.intersection(tree.geometries[q])) if rails[q].level == r.level else ():
                if p.geom_type == "Point":
                    r.line, at = _insert(r.line, np.array(p.coords[0]))
                    rails[q].line, _ = _insert(rails[q].line, at, move=True)


def _insert(line, p, move=False):
    """A line that has a corner at `p`. A corner close by is used instead, or moved there."""
    far = np.hypot(*(line - p).T)
    k = int(far.argmin())
    if far[k] < 0.5:
        if not move:
            return line, line[k].copy()
        line = line.copy()
        line[k] = p
        return line, p
    d = np.diff(line, axis=0)
    t = np.clip(((p - line[:-1]) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
    k = int(np.hypot(*(line[:-1] + d * t[:, None] - p).T).argmin())
    return np.insert(line, k + 1, p, axis=0), p


# ---------------------------------------------------------------- crossings

def spans(w) -> dict[int, list[tuple[float, float]]]:
    """Where each street crosses tracks at its own level: {id(road): [(from, to)]} in metres along it. Tracks side by side are one crossing."""
    rails = [r for r in heavy(w) if not r.bridge]
    out: dict[int, list] = {}
    if not rails:
        return out
    tree = _tree(rails)
    for r in w.roads:
        if not r.drivable or r.bridge or r.tunnel or len(r.line) < 2:
            continue
        line, got = LineString(r.line), []
        for q in tree.query(line, predicate="intersects"):
            for p in shapely.get_parts(line.intersection(tree.geometries[q])) if rails[q].level == r.level else ():
                at, reach = line.project(p.centroid), r.width / 2 + 12
                near = line.buffer(r.width / 2, cap_style="flat").intersection(tree.geometries[q].intersection(p.centroid.buffer(reach)).buffer(0.8, cap_style="flat"))
                s = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(near))) if not near.is_empty else np.array([at])
                s = s[np.abs(s - at) < reach]
                got.append((float(min(s.min(initial=at), at - 0.8)), float(max(s.max(initial=at), at + 0.8))))
        for a, b in sorted(got):
            have = out.setdefault(id(r), [])
            if have and a - have[-1][1] < 12:
                have[-1] = have[-1][0], max(b, have[-1][1])
            else:
                have.append((a, b))
    return out


def stops(w) -> list[tuple]:
    """Where drivers reach a crossing: (road, metres along it, direction of travel, (from, to)). Nobody is stopped on or between tracks."""
    rails = [LineString(r.line) for r in heavy(w) if not r.bridge]
    if not rails:
        return []
    tree, by, out = shapely.STRtree(rails), {id(r): r for r in w.roads}, []
    for key, own in spans(w).items():
        r = by[key]
        line = LineString(r.line)
        for a, b in own:
            for way in (1,) if r.oneway else (1, -1):
                at = a - STOP if way > 0 else b + STOP
                if not 0.5 < at < line.length - 0.5:
                    continue
                tail = substring(line, *sorted((at, float(np.clip(at - way * 7, 0, line.length)))))
                if not len(tree.query(tail, predicate="dwithin", distance=1.5)):
                    out.append((r, at, way, (a, b)))
    return out


# ---------------------------------------------------------------- ground

class Plan:
    """What railroads need of the ground."""

    def __init__(self, w, roadway, paved, feet, land):
        own = [r for r in heavy(w) if not r.bridge]
        lines = [LineString(r.line) for r in own]
        trams = [LineString(r.line) for r in getattr(w, "rails", ()) if r.tags.get("flush") and not r.bridge and len(r.line) > 1]
        union = lambda g: shapely.union_all(g) if len(g) else Polygon()
        self.high = 0.25 if _american(w) else 0.55
        track = union([q.buffer(1.68, cap_style="flat") for q in lines])
        self.platforms = [(q, tall) for p, tall in getattr(w, "platforms", ()) for q in shapely.get_parts(p.difference(track).difference(roadway).intersection(land))
                          if q.geom_type == "Polygon" and q.area > 12]
        shapes = [p for p, _ in self.platforms]
        bed = union([q.buffer(BED, cap_style="round", quad_segs=2) for q in lines])
        bed = bed.buffer(1.0, quad_segs=2).buffer(-1.0, quad_segs=2)          # no slits between two tracks
        self.bed = bed.intersection(land).difference(union([feet, *shapes]))
        rails = lambda some: [LineString(c) for q in some for side in (1, -1) if len(c := shapely.get_coordinates(q.offset_curve(side * GAUGE / 2))) > 1]
        heads = lambda some: union([q.buffer(HEAD / 2, cap_style="flat") for q in rails(some)])
        walks = [LineString(r.line).buffer(max(r.width / 2, 1.0), cap_style="flat") for r in w.roads
                 if not r.drivable and not r.bridge and not r.tunnel and r.cls != "steps" and len(r.line) > 1] if lines else []
        self.walk = union([paved, *walks]).intersection(self.bed).difference(roadway) if lines else Polygon()
        self.paved = union([self.walk, roadway.intersection(self.bed.buffer(0.5))])
        inside, beside = heads(lines), heads(trams)
        self.strips = [(union([inside, beside]).intersection(roadway), "road"), (inside.intersection(self.walk), "apron"),
                       (beside.intersection(land).difference(union([roadway, feet])), "land")]
        seal = inside.buffer(0.08, cap_style="flat")                          # dark rubber beside the rails
        self.seals = [(seal.intersection(roadway), "road"), (seal.intersection(self.walk), "apron")]
        self.near = union([q.buffer(1.3) for q in [*lines, *trams]])
        self.panel = union([q.buffer(PANEL, cap_style="flat") for q in lines]).intersection(roadway)
        self.tram = union([q.buffer(1.4, cap_style="flat") for q in trams]).intersection(land).difference(feet)
        self.yard = self.bed.buffer(5.0, quad_segs=2).intersection(union([a.poly for a in w.areas if a.cls == "railway"]))
        self.links = _links(w, self.platforms, self.bed, roadway, paved, feet) if shapes else Polygon()
        self._parts = [_Platform(p, self.high if tall else 0.25) for p, tall in self.platforms]
        self._tree = shapely.STRtree(shapes) if shapes else None

    def __bool__(self):
        return not (self.bed.is_empty and self.tram.is_empty and not self.platforms)

    def rise(self, x, y):
        """Height of platforms above the ground."""
        out = np.zeros(np.shape(x))
        if self._tree is not None and out.size:
            p, g = self._tree.query_nearest(shapely.points(x, y), all_matches=False)
            for k in np.unique(g):
                out[p[g == k]] = self._parts[k].rise(x[p[g == k]], y[p[g == k]])
        return out

    def ramps(self):
        return shapely.union_all([q.ramp for q in self._parts])

    def lines(self):
        """The painted line along the edges next to a track."""
        near = self.bed.buffer(0.6)
        return shapely.union_all([p.difference(p.buffer(-0.75, join_style="mitre")).difference(p.buffer(-0.45, join_style="mitre")).intersection(near) for p, _ in self.platforms]) \
            if self.platforms else Polygon()


def _american(w) -> bool:
    from . import signs
    return signs.country(w) in ("us", "ca")


class _Platform:
    """A platform is reached by a ramp at each end."""

    def __init__(self, p, high):
        c = np.asarray(shapely.minimum_rotated_rectangle(p).exterior.coords)[:4]
        d = max((c[1] - c[0], c[2] - c[1]), key=lambda v: np.hypot(*v))
        self.u, self.high = d / max(np.hypot(*d), 1e-6), high
        t = shapely.get_coordinates(p.exterior) @ self.u
        self.a, self.b = t.min(), t.max()
        self.long = min(high * RAMP, (self.b - self.a) / 3)
        n, m = np.array((-self.u[1], self.u[0])), c.mean(0)
        k = float(m @ n)
        box = lambda s0, s1: Polygon([self.u * s + n * (k + v) for s, v in ((s0, -99), (s1, -99), (s1, 99), (s0, 99))])
        self.ramp = p.intersection(shapely.union_all([box(self.a - 1, self.a + self.long), box(self.b - self.long, self.b + 1)]))

    def rise(self, x, y):
        t = x * self.u[0] + y * self.u[1]
        return self.high * np.clip(np.minimum(t - self.a, self.b - t) / max(self.long, 1e-6), 0, 1)


def _links(w, platforms, bed, roadway, paved, feet, reach=70.0):
    """Walks from the ends of the platforms to the next pavement, footway, street or station building."""
    goals = [LineString(r.line) for r in w.roads if not r.tunnel and not r.bridge and r.cls != "motorway" and len(r.line) > 1]
    goals = shapely.STRtree([*goals, *(b.poly for b in w.buildings if b.cls == "train_station")])
    out, block = [], shapely.union_all([feet.buffer(-0.3), bed])
    shapely.prepare(block)
    for p, _ in platforms:
        q = _Platform(p, 0.0)
        t = shapely.get_coordinates(p.exterior) @ q.u
        c = shapely.get_coordinates(p.exterior)
        best = None
        for end in (c[t < q.a + 1.0].mean(0), c[t > q.b - 1.0].mean(0)):
            for k in goals.query(Point(end), predicate="dwithin", distance=reach):
                way = shapely.shortest_line(Point(end), goals.geometries[k])
                if way.length < (best.length if best is not None else reach) and not block.intersects(way.difference(p.buffer(0.3))):
                    best = way
        if best is not None and best.length > 0.5:
            out.append(best.buffer(1.2, cap_style="square"))
    return shapely.union_all(out).difference(shapely.union_all([roadway, feet, bed, *(p for p, _ in platforms)])) if out else Polygon()


# ---------------------------------------------------------------- mesh

def build(w, strata, tiles, out) -> None:
    """Ballast and rails outside of streets, and on bridges."""
    plan = strata.rail
    if not plan:
        return
    tree = shapely.STRtree(tiles)
    tie = "track_wood" if _american(w) else "track"
    decks = {id(d.road): d for d in strata.decks}
    shapely.prepare(plan.bed)
    for number, r in enumerate(getattr(w, "rails", ())):
        line = LineString(r.line)
        if r.bridge and r.tags.get("flush"):
            _on_street(line, strata, tree, out)
            continue
        if r.tags.get("flush") or r.bridge and id(r) not in decks or line.length < 1:
            continue
        s = [np.linspace(0, line.length, max(1, round(line.length / SPAN)) + 1)]
        if not r.bridge:
            edges = shapely.get_coordinates(line.intersection(plan.paved.boundary)) if not plan.paved.is_empty else ()
            s.append(shapely.line_locate_point(line, shapely.points(edges)) if len(edges) else [])
        s = np.unique(np.round(np.concatenate(s), 2))
        at = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        mid = shapely.line_interpolate_point(line, (s[:-1] + s[1:]) / 2)
        if r.bridge:
            z, far = decks[id(r)].z(*at.T), np.full(len(s), 99.0)
            use = np.ones(len(mid), bool)
            far = _near_paved(plan, at)
        else:
            z, far = strata.z(*at.T), _near_paved(plan, at)
            use = shapely.contains_xy(plan.bed, shapely.get_x(mid), shapely.get_y(mid)) & ~shapely.intersects(plan.paved, mid)
        f = np.clip(far / GRADE, 0, 1)
        top = z + 0.012 + (TOP - 0.012) * f + 0.004 * (number % 4) * f
        under = top - 0.02 - 0.12 * f
        t = np.gradient(at, axis=0)
        n = np.column_stack((-t[:, 1], t[:, 0])) / np.maximum(np.hypot(*t.T), 1e-6)[:, None]
        p = lambda off, h: np.column_stack((at + n * off, h))
        home = np.full(len(mid), -1)
        i, k = tree.query(mid, predicate="intersects")
        home[i] = k
        wide = 1.45
        low = BED - 0.1 if not r.bridge else 1.9
        for tile in np.unique(home[home >= 0]):
            k = np.flatnonzero(use & (home == tile))
            if not len(k):
                continue
            for a, b, va, vb in ((p(-low, z - 0.06), p(-wide, under), 0.0, 0.16), (p(-wide, under), p(wide, under), 0.16, 0.84), (p(wide, under), p(low, z - 0.06), 0.84, 1.0)):
                _band(out[tile], tie, "GRAVEL_SMALL", a, b, s / 2.4, va, vb, k)
            for side in (GAUGE / 2, -GAUGE / 2):
                l, h = side - HEAD / 2, side + HEAD / 2
                _band(out[tile], "rail", None, p(l, top), p(h, top), s / 2, 0.0, 0.3, k)
                _band(out[tile], "rust", None, p(l, under - 0.02), p(l, top), s / 2, 0.0, 0.3, k)
                _band(out[tile], "rust", None, p(h, top), p(h, under - 0.02), s / 2, 0.0, 0.3, k)


def _near_paved(plan, at):
    return np.full(len(at), 99.0) if plan.paved.is_empty else shapely.distance(plan.paved, shapely.points(at))


def _band(mb, mat, col, p, q, u, v0, v1, k) -> None:
    """Quads between two lines, seen from the side where `q` lies to the left of `p`."""
    pos = np.stack((p[k], p[k + 1], q[k + 1], q[k]), 1).reshape(-1, 3)
    low = np.floor(u[k])
    uv = np.stack([np.column_stack((a, np.full(len(k), v))) for a, v in ((u[k] - low, v0), (u[k + 1] - low, v0), (u[k + 1] - low, v1), (u[k] - low, v1))], 1)
    base = np.arange(len(k))[:, None] * 4
    mb.add(mat, pos, uv.reshape(-1, 2), np.concatenate((base + (0, 1, 2), base + (0, 2, 3))), collide=col)


def _on_street(line, strata, tree, out) -> None:
    """Rails of a tram on the bridge of a street."""
    from .bridges import CURB
    s = np.linspace(0, line.length, max(1, round(line.length / SPAN)) + 1)
    at = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    z = np.full(len(s), np.nan)
    for d in strata.decks:
        if d.road.drivable:
            k = shapely.contains_xy(d.outline, *at.T)
            z[k] = np.fmax(z[k], d.z(*at[k].T) - CURB + 0.02)
    ok = np.flatnonzero(~np.isnan(z[:-1]) & ~np.isnan(z[1:]))
    t = np.gradient(at, axis=0)
    n = np.column_stack((-t[:, 1], t[:, 0])) / np.maximum(np.hypot(*t.T), 1e-6)[:, None]
    for k in ok:
        home = tree.query(Point((at[k] + at[k + 1]) / 2), predicate="intersects")
        for side in (GAUGE / 2, -GAUGE / 2) if len(home) else ():
            _band(out[home[0]], "rail", None, *(np.column_stack((at + n * (side + h), z)) for h in (-HEAD / 2, HEAD / 2)), s / 2, 0.0, 0.3, np.array([k]))


# ---------------------------------------------------------------- signs

def posts(w, ground) -> list[tuple]:
    """Signs at crossings: (x, y, direction of travel, with lights and a gate, width of the lanes the gate closes)."""
    from .signs import spot
    from .world import STREETS
    out = []
    for r, at, way, _ in stops(w):
        got = spot(r, at, way, ground)
        if got is not None and not any(math.hypot(x - got[0][0], y - got[0][1]) < 3 and u @ got[1] > 0.5 for x, y, u, *_ in out):
            out.append((*map(float, got[0]), got[1], r.cls in STREETS, r.width if r.oneway else r.width / 2))
    return out


def ahead(w) -> list[tuple]:
    """Where a sign announces the crossing: (road, metres along it, direction of travel)."""
    from .world import STREETS
    return [(r, at - way * 60, way) for r, at, way, _ in stops(w) if r.cls in STREETS and 3 < at - way * 60 < LineString(r.line).length - 3]


def boards(w) -> list[tuple]:
    """Plates with the name of the station: (point, name, direction they face), two to a platform."""
    out, named = [], [s for s in getattr(w, "stations", ()) if s[2]]
    for p, _ in getattr(w, "platforms", ()) if named else ():
        x, y, name = min(named, key=lambda s: p.distance(Point(s[:2])))
        if p.distance(Point(x, y)) > 250:
            continue
        q = _Platform(p, 0.0)
        n = np.array((-q.u[1], q.u[0]))
        for f in (0.33, 0.67):
            across = p.intersection(LineString([q.u * (q.a + f * (q.b - q.a)) + n * v for v in (-9999, 9999)]))
            if across.length > 1.2:
                out.append((np.array(across.centroid.coords[0]), name, n))
    return out


def equip(w, sheets, tree, meshes, ground) -> None:
    """Crossbucks, and where a street crosses, red lamps and an open gate. Sets poles so that nothing else is put there."""
    from .signs import _bar, _fan
    us = _american(w)
    for x, y, u, gate, wide in posts(w, ground):
        home = tree.query(Point(x, y), predicate="intersects")
        if not len(home):
            continue
        mb, z = meshes[home[0]], float(w.surface(x, y))
        face, right = np.array((*-u, 0.0)), np.array((u[1], -u[0], 0.0))            # `right` of the driver
        up, base = np.array((0, 0, 1.0)), np.array((x, y, z))
        w.poles.append((x, y))
        _bar(mb, (x, y), z - 0.3, z + (3.75 if us or gate else 3.0), 0.055)

        def plate(kind, mid, wide_, high, turn=0.0, back=True):
            cell = sheets.symbol(kind)
            if cell is None:
                return
            tex, u0, v0, u1, v1 = cell
            a, b = right * math.cos(turn) + up * math.sin(turn), up * math.cos(turn) - right * math.sin(turn)
            corner = np.array(((-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)))
            part = min(1.0, high / wide_)                    # the picture lies in the middle of its cell
            pts = mid + face * 0.075 + corner[:, :1] * wide_ * a + corner[:, 1:] * high * b
            uv = np.column_stack((u0 + (corner[:, 0] + 0.5) * (u1 - u0), (v0 + v1) / 2 - corner[:, 1] * part * (v1 - v0)))
            _fan(mb, tex, pts, uv, face)
            if back:
                _fan(mb, "steel", pts - face * 0.012, uv, -face)

        top = base + up * (3.25 if us or gate else 2.5)
        plate("cross_a_us" if us else "cross", top, 1.22, 0.23, math.radians(45))
        plate("cross_b_us" if us else "cross", top + face * 0.02, 1.22, 0.23, math.radians(-45))
        if gate:
            plate("lamps", base + up * 2.35 + face * 0.05, 1.15, 0.46)
            foot = base - face[:3] * 0.75
            _bar(mb, tuple(foot[:2]), z - 0.3, z + 1.25, 0.2)
            arm = min(max(wide, 3.0), 7.0)                   # stands nearly upright: no trains run
            lean = np.array((*(-right[:2]), 0.0)) * math.sin(math.radians(6)) + up * math.cos(math.radians(6))
            cell = sheets.symbol("gate")
            if cell is not None:
                tex, u0, v0, u1, v1 = cell
                a, b = foot + up * 1.05, foot + up * 1.05 + lean * arm
                for side in (face, -face):
                    e = np.cross(up, side) * 0.07
                    _fan(mb, tex, np.array((a - e, a + e, b + e, b - e)) + side * 0.21, np.array(((u0, v1), (u1, v1), (u1, v0), (u0, v0))), side)
