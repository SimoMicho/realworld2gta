"""Bridge decks: a closed cross-section swept along the road, with kerbs, parapets, paint and pillars."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

from .mesh import MeshBuilder
from .roads import SIDEWALK, lane_plan, offset, section, stations, strip, yellow_centre
from .world import STREETS, Road, World

CURB = 0.14
THICK = {True: 0.85, False: 0.45}   # deck depth below the kerb top, by solid
PIER_GAP = 22.0


class Deck:
    """One bridge: its outline in plan and the height of its top."""

    def __init__(self, r: Road):
        self.road = r
        self.half = r.width / 2 if r.drivable else max(r.width / 2, 1.2)
        self.walk = SIDEWALK - 0.2 if r.cls in STREETS else 0.4 if r.drivable else 0.0
        self.edge = self.half + self.walk
        self.line = LineString(r.line)
        self.outline = strip(r.line, 0, self.line.length, 0, 2 * self.edge + 0.5)
        self.solid = r.drivable or r.width >= 5               # wide footbridges are masonry, narrow ones planks
        self.depth = THICK[self.solid]

    def z(self, x, y):
        at = shapely.line_locate_point(self.line, shapely.points(x, y))
        return np.interp(at, stations(self.road.line), self.road.z)


def decks(w: World) -> list[Deck]:
    """Bridges worth building; footways drawn along a road bridge are its sidewalks already."""
    found = [Deck(r) for r in w.roads if r.bridge and not r.tunnel and len(r.line) > 1
             and stations(r.line)[-1] > 1.5 and w.extent.intersects(LineString(r.line))]
    out = []
    for d in sorted(found, key=lambda d: -d.edge):
        beside = [o for o in out if o.edge > d.edge and o.outline.distance(d.line) < 0.1]
        cover = shapely.union_all([o.line.buffer(o.edge + 1.5) for o in beside]) if beside else None
        if d.road.drivable or cover is None or d.line.intersection(cover).length < 0.5 * d.line.length:
            out.append(d)
    return out


def _profile(d: Deck, yellow: bool):
    """Closed cross-section [(offset left, height, material, collision, dashed)], each entry starting an edge."""
    e, h, t = d.edge, d.half, -d.depth
    if not d.solid:
        return [(e, t, "bridge", "CONCRETE", False), (e, 0, "planks", "WOOD_SOLID_MEDIUM", False),
                (-e, 0, "bridge", "CONCRETE", False), (-e, t, "bridge", "CONCRETE", False)]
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


def build(w: World, found: list[Deck], tiles, out: list[MeshBuilder], blocked) -> None:
    """Add every deck to the tile under each of its spans. `blocked(x, y)` is true where no pillar may stand."""
    tree, yellow = shapely.STRtree(tiles), yellow_centre(w)
    for d in found:
        length = d.line.length
        s = np.linspace(0, length, max(1, round(length / (4.5 if d.road.drivable else 6.0))) + 1)
        line = np.column_stack([np.interp(s, stations(d.road.line), d.road.line[:, i]) for i in (0, 1)])
        z = np.interp(s, stations(d.road.line), d.road.z)
        mid = shapely.points((line[:-1] + line[1:]) / 2)
        home = np.full(len(mid), -1)
        i, t = tree.query(mid, predicate="intersects")
        home[i] = t
        prof = _profile(d, yellow)
        rail = [np.column_stack((offset(line, o), z + h)) for o, h, *_ in prof]
        across = np.concatenate(([0], np.cumsum([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:] + prof[:1])])))
        for tile in np.unique(home[home >= 0]):
            k = np.nonzero(home == tile)[0]
            for n, (_, _, mat, col, dashed) in enumerate(prof):
                p, q = rail[n], rail[(n + 1) % len(prof)]
                for m, use in ((mat, k[k % 2 == 0]), ("road", k[k % 2 != 0])) if dashed else ((mat, k),):
                    _loft(out[tile], m, col, p, q, s, across[n], across[n + 1], use)
            if not d.solid:
                for side in (d.edge - 0.05, 0.05 - d.edge):
                    _railing(out[tile], offset(line, side), z, s, k)
        _pillars(w, d, tree, out, blocked)


def _loft(mb, mat, col, p, q, s, v0, v1, k):
    if not len(k):
        return
    pos = np.stack((p[k], q[k], q[k + 1], p[k + 1]), 1).reshape(-1, 3)
    uv = np.stack([np.column_stack((s[k + e], np.full(len(k), v))) for e, v in ((0, v0), (0, v1), (1, v1), (1, v0))], 1)
    base = np.arange(len(k))[:, None] * 4
    mb.add(mat, pos, uv.reshape(-1, 2) / 3, np.concatenate((base + (0, 1, 2), base + (0, 2, 3))), collide=col)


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


def _pillars(w, d, tree, out, blocked):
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
        if top - low < 2.2 or not len(home) or blocked(mid[:1], mid[1:])[0]:
            continue
        side = np.array((-f[1], f[0]))
        thick = 0.7 if d.solid else 0.3
        c = [mid + side * wide * i + f * thick * j for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        c = c[::-1]
        for p, q in zip(c, c[1:] + c[:1]):
            out[home[0]].quad("bridge", (*p, low - 1.5), (*q, low - 1.5), (*q, top + 0.05), (*p, top + 0.05),
                              (0, 0), (np.hypot(*(q - p)) / 3, (top - low + 1.5) / 3), collide="CONCRETE")
