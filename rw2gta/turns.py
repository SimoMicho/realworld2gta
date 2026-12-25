"""Room for cars that turn: corners of houses standing in the curve are cut off, as old towns do it for the same reason.

The game leads its traffic from path node to path node and cuts the corner between them. In towns with houses at the kerb such
a car hits the wall, and because it never reverses it blocks the crossing for good.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

LEG = 12.0                   # a car leaves its lane this far before the lanes cross; with 9 it would have missed the corner it hit on Bali
ROOM = 1.9                   # from the middle of a car to the wall: half a van, its rear swinging in, some air
WIDE = 1.4                   # the same on a straight street
DEEP = 3.0                   # no cut goes deeper than this
SHARE, MOST = 0.25, 30.0     # nor more than this part of the house, or this many m2


@dataclasses.dataclass
class Turn:
    middle: np.ndarray       # points along the curve that the middle of the car follows
    along: np.ndarray        # unit vectors, the direction there
    path: shapely.Geometry   # ground the car sweeps


def _outer(road, way, right) -> float:
    """Distance of the lane next to that side from the road's line, to the right of someone driving in direction `way`, as the game sees it."""
    from .traffic import LANE, NARROW_LANE, lanes
    forward, backward, narrow, gap = lanes(road)
    n = forward if way > 0 else backward
    size = NARROW_LANE if narrow else LANE
    axis = -way * (road.layout.axis if road.layout else 0.0)
    if not (forward and backward):
        return axis + ((n - 1) / 2 if right else (1 - n) / 2) * size
    if gap == 15:                                            # single track: both directions in the middle
        return axis
    return axis + gap / 2 + (n - 0.5 if right else 0.5) * size


def _driven(r) -> bool:
    return r.drivable and not r.bridge and not r.tunnel and r.subclass != "driveway" and len(r.line) > 1


def _arms(w):
    """{place: [(road, +1 or -1 away from the place along its line, unit vector away)]} for junctions, joints and sharp bends."""
    out: dict = {}
    for r in w.roads:
        if not _driven(r):
            continue
        line = LineString(r.line)
        places = {key: float(np.clip(at, 0, 1)) * line.length for key, at in r.connectors}
        if len(r.line) > 2:
            d = np.diff(r.line, axis=0)
            turn = np.abs((np.diff(np.arctan2(d[:, 1], d[:, 0])) + math.pi) % (2 * math.pi) - math.pi)
            s = np.cumsum(np.hypot(*d.T))
            known = list(places.values())
            places |= {(id(r), int(i)): float(s[i]) for i in np.flatnonzero(turn > 0.6) if not any(abs(s[i] - k) < 1 for k in known)}
        for key, at in places.items():
            p = np.array(line.interpolate(at).coords[0])
            for way in (1, -1):
                far = at + way * 9.0
                far = min(max(far, 0.0), line.length)
                q = np.array(line.interpolate(far).coords[0])
                if np.hypot(*(q - p)) > 1.5:
                    out.setdefault(key, []).append((r, way, (q - p) / np.hypot(*(q - p)), p))
    return out


def find(w) -> list[Turn]:
    """Every curve that traffic may drive."""
    out = []
    for arms in _arms(w).values():
        for a in arms:
            for b in arms:
                if a is b or a[0].oneway and a[1] > 0 or b[0].oneway and b[1] < 0:
                    continue                                 # nobody arrives through a, or leaves through b
                came, goes, p = -a[2], b[2], (a[3] + b[3]) / 2
                cos, sin = float(came @ goes), float(came[0] * goes[1] - came[1] * goes[0])
                if cos > 0.82 or cos < -0.87:                # straight on, or back
                    continue
                right = sin < 0
                side = lambda u: np.array((u[1], -u[0]))
                p1 = p + side(came) * _outer(a[0], -a[1], right)
                p2 = p + side(goes) * _outer(b[0], b[1], right)
                k = float((p2 - p1)[0] * goes[1] - (p2 - p1)[1] * goes[0]) / sin
                corner = p1 + came * k
                if np.hypot(*(corner - p)) > 14:
                    continue
                start, end = corner - came * LEG, corner + goes * LEG
                t = np.linspace(0.12, 0.88, 7)[:, None]
                middle = (1 - t) ** 2 * start + 2 * t * (1 - t) * corner + t * t * end
                along = (1 - t) * came + t * goes
                out.append(Turn(middle, along / np.hypot(*along.T)[:, None], LineString(middle).buffer(ROOM - 0.3, quad_segs=2)))
    return out


def _cut(poly, full, at, away, room):
    """The house without what lies less than `room` from the point in direction `away`, cut along a straight line. None if that costs too much
    of its `full` area, earlier cuts included."""
    across = np.array((-away[1], away[0])) * 60
    behind, edge = at - away * 0.5, at + away * room
    gone = poly.intersection(Polygon((behind - across, behind + across, edge + across, edge - across)))
    if gone.is_empty or room - float((shapely.get_coordinates(gone) @ away).min() - at @ away) > DEEP:
        return None
    rest = poly.difference(gone).buffer(-0.3, join_style="mitre").buffer(0.3, join_style="mitre")       # without splinters
    rest = max(shapely.get_parts(rest), key=lambda g: g.area, default=None)
    return rest if rest is not None and rest.is_valid and rest.area > full - min(SHARE * full, MOST) else None


def clear(w) -> int:
    """Cut the corners of houses off that stand in a curve. Sets `w.turns` for whatever is placed later; returns the number of houses."""
    found = find(w)
    w.turns = [t.path for t in found]
    houses = [b for b in w.buildings if b.min_height < 4.5 and not b.special]
    if not found or not houses:
        return 0
    tree, full = shapely.STRtree([b.poly for b in houses]), [b.poly.area for b in houses]
    for t in found:
        for i in tree.query(t.path, predicate="intersects"):
            b = houses[i]
            for _ in range(3):
                had = b.poly.intersection(t.path).area
                if had < 0.1:
                    break
                tries = [(b.poly.area - c.area + 5 * c.intersection(t.path).area, c) for at, along in zip(t.middle, t.along)
                         for away in (np.array((along[1], -along[0])), np.array((-along[1], along[0]))) if (c := _cut(b.poly, full[i], at, away, ROOM - 0.25)) is not None]
                cost, best = min(tries, key=lambda x: x[0], default=(0, None))       # the line that takes least and leaves least in the way
                if best is None or best.intersection(t.path).area > 0.8 * had:
                    break
                b.poly, b.cut = best, True
    for r in w.roads:                                                    # and whoever stands in the lane of a straight street
        if not _driven(r):
            continue
        for p, q in zip(r.line[:-1], r.line[1:]):
            size = float(np.hypot(*(q - p)))
            if size < 1:
                continue
            u = (q - p) / size
            n = np.array((u[1], -u[0]))
            for way in {1: (1,), -1: (-1,)}.get(r.oneway, (1, -1)):
                at = p + n * way * _outer(r, way, True)
                lane = LineString((at, at + q - p)).buffer(WIDE - 0.1, cap_style="flat")
                for i in tree.query(lane, predicate="intersects"):
                    b = houses[i]
                    for side in (n, -n):
                        if b.poly.intersects(lane) and (rest := _cut(b.poly, full[i], at, side, WIDE)) is not None and not rest.intersects(lane):
                            b.poly, b.cut = rest, True
    return sum(b.cut for b in houses)
