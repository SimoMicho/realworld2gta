"""Bridge decks: a closed cross-section swept along the road, with kerbs, parapets, paint and pillars."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

from . import rail
from .mesh import MeshBuilder
from .roads import SIDEWALK, lane_plan, offset, section, stations, strip, yellow_centre
from .world import STREETS, Road, World

CURB = 0.14
THICK = {True: 0.85, False: 0.45}   # deck depth below the kerb top, by solid
PIER_GAP = 22.0
ROADS = (1, 3)               # ground.ROAD and ground.APRON: no pillar may stand there


class Deck:
    """One bridge: its outline in plan and the height of its top."""

    def __init__(self, r: Road):
        self.road = r
        self.rail = r.cls == "rail"
        self.half = r.width / 2 if r.drivable else max(r.width / 2, 1.2)
        self.walk = SIDEWALK - 0.2 if r.cls in STREETS else 0.4 if r.drivable else 0.0
        self.edge = self.half + self.walk
        self.line = LineString(r.line)
        self.outline = strip(r.line, 0, self.line.length, 0, 2 * self.edge + 0.5)
        self.solid = r.drivable or self.rail or r.width >= 5               # wide footbridges are masonry, narrow ones planks
        self.depth = THICK[self.solid]

    def widen(self, edge: float) -> None:
        if edge > self.edge:
            self.half = self.edge = edge
            self.outline = strip(self.road.line, 0, self.line.length, 0, 2 * edge + 0.5)

    def walk_to(self, edge: float) -> None:
        """Pavements out to this distance from the middle."""
        if edge > self.edge:
            self.walk, self.edge = edge - self.half, edge
            self.outline = strip(self.road.line, 0, self.line.length, 0, 2 * edge + 0.5)

    def z(self, x, y):
        at = shapely.line_locate_point(self.line, shapely.points(x, y))
        return np.interp(at, stations(self.road.line), self.road.z)


def decks(w: World) -> list[Deck]:
    """Bridges worth building; footways drawn along a road bridge are its sidewalks already."""
    found = [Deck(r) for r in [*w.roads, *rail.heavy(w)] if r.bridge and not r.tunnel and len(r.line) > 1
             and stations(r.line)[-1] > 1.5 and w.extent.intersects(LineString(r.line))]
    # the sidewalks of a bridge for pedestrians are often mapped apart from it: one wide deck instead of three narrow ones
    for d in [d for d in found if d.solid and not d.road.drivable and not d.rail]:
        around = d.line.buffer(d.edge + 8.0, cap_style="flat")
        for o in [o for o in found if not o.solid]:
            if o.line.intersection(around).length > 0.75 * o.line.length and o.line.length > 0.6 * d.line.length:
                side = shapely.distance(d.line, shapely.points(o.line.segmentize(4.0).coords))
                d.widen(float(np.median(side)) + o.edge)
                found.remove(o)
    # and so are those of a road bridge: they become its own pavement instead of planks hanging beside it
    for d in [d for d in found if d.road.drivable]:
        around = d.line.buffer(d.edge + 7.5, cap_style="flat")
        for o in [o for o in found if not o.road.drivable and not o.rail and o.half < 2.5]:
            if abs(o.road.level - d.road.level) < 2 and o.line.intersection(around).length > 0.7 * o.line.length:
                side = float(np.median(shapely.distance(d.line, shapely.points(o.line.segmentize(4.0).coords))))
                if o.line.length > 0.6 * d.line.length:
                    d.walk_to(side + o.half)
                found.remove(o)
    out = []
    for d in sorted(found, key=lambda d: -d.edge):
        beside = [o for o in out if o.edge > d.edge and o.outline.distance(d.line) < 0.1]
        cover = shapely.union_all([o.line.buffer(o.edge + 1.5) for o in beside]) if beside else None
        if d.road.drivable or d.rail or cover is None or d.line.intersection(cover).length < 0.5 * d.line.length:
            out.append(d)
    return out


def _profile(d: Deck, yellow: bool):
    """Closed cross-section [(offset left, height, material, collision, dashed)], each entry starting an edge."""
    e, h, t = d.edge, d.half, -d.depth
    if not d.solid:
        return [(e, t, "bridge", "CONCRETE", False), (e, 0, "planks", "WOOD_SOLID_MEDIUM", False),
                (-e, 0, "bridge", "CONCRETE", False), (-e, t, "bridge", "CONCRETE", False)]
    if d.rail:
        return [(e + 0.25, t, "bridge", "CONCRETE", False), (e + 0.25, 0.45, "bridge", "CONCRETE", False),
                (e, 0.45, "bridge", "CONCRETE", False), (e, 0, "gravel", "GRAVEL_SMALL", False),
                (-e, 0, "bridge", "CONCRETE", False), (-e, 0.45, "bridge", "CONCRETE", False),
                (-e - 0.25, 0.45, "bridge", "CONCRETE", False), (-e - 0.25, t, "bridge", "CONCRETE", False)]
    if not d.road.drivable:
        return [(e + 0.25, t, "bridge", "CONCRETE", False), (e + 0.25, 0.9, "bridge", "CONCRETE", False),
                (e, 0.9, "bridge", "CONCRETE", False), (e, 0, "paving", "PAVING_SLAB", False),
                (-e, 0, "bridge", "CONCRETE", False), (-e, 0.9, "bridge", "CONCRETE", False),
                (-e - 0.25, 0.9, "bridge", "CONCRETE", False), (-e - 0.25, t, "bridge", "CONCRETE", False)]
    top = [(e + 0.25, t, "bridge", "CONCRETE", False), (e + 0.25, 0.9, "bridge", "CONCRETE", False),
           (e, 0.9, "bridge", "CONCRETE", False), (e, 0, "sidewalk", "CONCRETE_PAVEMENT", False),
           (h, 0, "curb", "CONCRETE", False)]
    at = h
    for shift, dashed, colour in sorted(lane_plan(d.road, yellow), reverse=True):
        if at > shift + 0.07 and shift - 0.07 > -h:
            top += [(at, -CURB, "road", "TARMAC", False), (shift + 0.065, -CURB, colour, "TARMAC", dashed)]
            at = shift - 0.065
    return top + [(at, -CURB, "road", "TARMAC", False), (-h, -CURB, "curb", "CONCRETE", False),
                  (-h, 0, "sidewalk", "CONCRETE_PAVEMENT", False), (-e, 0, "bridge", "CONCRETE", False),
                  (-e, 0.9, "bridge", "CONCRETE", False), (-e - 0.25, 0.9, "bridge", "CONCRETE", False),
                  (-e - 0.25, t, "bridge", "CONCRETE", False)]


def _joins(strata, d: Deck, line, z):
    """True for points of a deck's edge that touch another carriageway at the same level: no parapet there."""
    x, y = line.T
    if d.rail:                                               # tracks side by side share one deck
        out = np.zeros(len(x), bool)
        for o in strata.decks:
            if o is not d and o.rail and o.outline.intersects(d.outline):
                k = shapely.dwithin(o.outline, shapely.points(line), 0.3)
                out[k] |= np.abs(o.z(x[k], y[k]) - z[k]) < 1.0
        return out
    out = np.abs(strata.z(x, y) + CURB - z) < 0.5
    out &= shapely.dwithin(strata.roadway, shapely.points(line), 0.3)
    for o in strata.decks:
        if o is not d and o.road.drivable and o.outline.intersects(d.outline):
            k = shapely.contains_xy(o.outline, x, y)
            out[k] |= np.abs(o.z(x[k], y[k]) - z[k]) < 1.5
    return out


def build(w: World, strata, tiles, out: list[MeshBuilder]) -> None:
    """Add every deck of the partition to the tile under each of its spans."""
    tree, yellow = shapely.STRtree(tiles), yellow_centre(w)
    for number, d in enumerate(strata.decks):
        length = d.line.length
        s = np.linspace(0, length, max(1, round(length / (4.5 if d.road.drivable else 6.0))) + 1)
        line = np.column_stack([np.interp(s, stations(d.road.line), d.road.line[:, i]) for i in (0, 1)])
        z = np.interp(s, stations(d.road.line), d.road.z) - 0.012 * (number % 4)   # merging decks must not be coplanar
        mid = shapely.points((line[:-1] + line[1:]) / 2)
        home = np.full(len(mid), -1)
        i, t = tree.query(mid, predicate="intersects")
        home[i] = t
        prof = _profile(d, yellow)
        gap = {}
        for side in (1, -1):
            edge = offset(line, side * d.edge)
            gap[side] = _joins(strata, d, (edge[:-1] + edge[1:]) / 2, (z[:-1] + z[1:]) / 2) if d.road.drivable or d.rail \
                else np.zeros(len(z) - 1, bool)
        rail = [np.column_stack((offset(line, o), z + h)) for o, h, *_ in prof]
        across = np.concatenate(([0], np.cumsum([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:] + prof[:1])])))
        for tile in np.unique(home[home >= 0]):
            k = np.nonzero(home == tile)[0]
            for n, (o, h, mat, col, dashed) in enumerate(prof):
                p, q = rail[n], rail[(n + 1) % len(prof)]
                here = k[~gap[1 if o > 0 else -1][k]] if max(h, prof[(n + 1) % len(prof)][1]) > 0.4 else k
                for m, use in ((mat, here[here % 2 == 0]), ("road", here[here % 2 != 0])) if dashed else ((mat, here),):
                    _loft(out[tile], m, col, p, q, s, across[n], across[n + 1], use, below=n == len(prof) - 1)
            if not d.solid:
                for side in (d.edge - 0.05, 0.05 - d.edge):
                    _railing(out[tile], offset(line, side), z, s, k)
        _pillars(w, strata, d, tree, out)
        _abutments(w, strata, d, tree, out)


def _abutments(w, strata, d, tree, out, thick=1.4):
    """Solid ends: where the ground beside a road falls away, a deck must not stop in mid-air."""
    length = d.line.length
    if length < 4 * thick:
        return
    others = [o for o in strata.decks if o is not d]
    for end, way in ((0.0, 1), (length, -1)):
        a, b = (np.array(d.line.interpolate(end + way * t).coords[0]) for t in (-0.0, thick))
        if any(o.outline.distance(shapely.Point(a)) < 0.3 and abs(float(o.z(*a)) - float(d.z(*a))) < 1 for o in others):
            continue                                         # the next span goes on from here
        f = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        side = np.array((-f[1], f[0])) * (d.edge + 0.25)
        c = np.array([a + side, a - side, b - side, b + side])                 # counter-clockwise from above or reversed, put right below
        if shapely.linearrings(np.vstack((c, c[:1]))).is_ccw:
            c = c[::-1]
        ground = strata.z(*np.vstack((c, (c + np.roll(c, 1, 0)) / 2)).T)
        top = d.z(*c.T) - d.depth + 0.03
        home = tree.query(shapely.Point((a + b) / 2), predicate="intersects")
        if not len(home) or (top - ground[:4]).max() < 0.15:
            continue
        if np.isin(strata.kinds[strata.label(*c.T)], (1,)).any() and (top - ground[:4]).max() > 2.0:
            continue                                         # a road runs right below
        low = float(ground.min()) - 0.6
        for i in range(4):
            p, q = c[i], c[(i + 1) % 4]
            u, v = float(np.hypot(*(q - p))) / 4, (max(top) - low) / 4
            out[home[0]].quad("wall", (*q, low), (*p, low), (*p, top[i]), (*q, top[(i + 1) % 4]), (0, 0), (u, v), collide="CONCRETE")


def _loft(mb, mat, col, p, q, s, v0, v1, k, below=False):
    """Faces between two edges. Those `below` a deck get normals that lean to the side: the game gives faces that look
    straight down almost no light, and in the shadow of the deck nobody sees the difference in direction."""
    if not len(k):
        return
    pos = np.stack((p[k], q[k], q[k + 1], p[k + 1]), 1).reshape(-1, 3)
    uv = np.stack([np.column_stack((s[k + e], np.full(len(k), v))) for e, v in ((0, v0), (0, v1), (1, v1), (1, v0))], 1)
    base = np.arange(len(k))[:, None] * 4
    lean = None
    if below:
        side = (q[k] - p[k]) * (1, 1, 0)
        side /= np.maximum(np.hypot(*side[:, :2].T), 1e-9)[:, None]
        lean = np.repeat(0.95 * side - (0, 0, 0.31), 4, 0)
    mb.add(mat, pos, uv.reshape(-1, 2) / 3, np.concatenate((base + (0, 1, 2), base + (0, 2, 3))), collide=col, normals=lean)


def _railing(mb, line, z, s, k):
    """Two bars and a post per span, seen from both sides."""
    for lo, hi in ((0.95, 1.05), (0.45, 0.52)):
        p, q = np.column_stack((line, z + lo)), np.column_stack((line, z + hi))
        _loft(mb, "steel", "METAL_SOLID_MEDIUM", p, q, s, 0, 0.1, k)
        _loft(mb, "steel", "METAL_SOLID_MEDIUM", q, p, s, 0, 0.1, k)
    d = np.append(line[1:] - line[:-1], line[-1:] - line[-2:-1], axis=0)
    d *= 0.05 / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    for i in k:
        a, b, zz = line[i] - d[i], line[i] + d[i], z[i]
        for u, v in ((a, b), (b, a)):
            mb.quad("steel", (*u, zz), (*v, zz), (*v, zz + 1), (*u, zz + 1), (0, 0), (0.1, 0.5), collide=None)


def _pillars(w, strata, d, tree, out):
    lower = [o for o in strata.decks if o is not d and o.outline.intersects(d.outline)]
    length = d.line.length
    n = int(length // PIER_GAP)
    wide = d.half * (0.75 if d.solid else 0.5)
    for k in range(1, n + 1):
        at = k * length / (n + 1)
        a, b = section(d.road.line, max(at - 1, 0), min(at + 1, length))[[0, -1]]
        mid, f = (a + b) / 2, (b - a) / max(np.hypot(*(b - a)), 1e-6)
        top = float(d.z(*mid)) - d.depth
        low = float(w.height(*mid))
        home = tree.query(shapely.Point(mid), predicate="intersects")
        if top - low < 2.2 or not len(home):
            continue
        side = np.array((-f[1], f[0]))
        thick = 0.7 if d.solid else 0.3
        c = [mid + side * wide * i + f * thick * j for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        c = c[::-1]
        foot = np.array([mid, *c])
        on_road = np.isin(strata.kinds[strata.label(*foot.T)], ROADS).any()
        if on_road or any(shapely.contains_xy(o.outline, *foot.T).any() and o.z(*mid) < top for o in lower):
            continue
        for p, q in zip(c, c[1:] + c[:1]):
            out[home[0]].quad("bridge", (*p, low - 1.5), (*q, low - 1.5), (*q, top + 0.05), (*p, top + 0.05),
                              (0, 0), (np.hypot(*(q - p)) / 3, (top - low + 1.5) / 3), collide="CONCRETE")
