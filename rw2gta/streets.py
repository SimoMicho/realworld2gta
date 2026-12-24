"""Ordinary houses do not come one by one: who built them, and when.

The map gives most houses an outline and a height at best. But a street shows more than a house: rows of touching houses
with the same outline were built as one, the same outline again and again is an estate with a handful of models, and the
size of the houses, their garages and the room between them tell roughly when a neighbourhood was built. `settle` writes
that down in `Building.family` (same house), `Building.model` (same design, other colours) and `Building.era`.
"""
from __future__ import annotations

import numpy as np
import shapely

from .world import World

NEAR = 110.0                                                 # metres: what counts as one neighbourhood


def _groups(n, pairs):
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i, j in pairs:
        root[find(i)] = find(j)
    return [find(i) for i in range(n)]


def _sides(poly):
    c = shapely.get_coordinates(poly.minimum_rotated_rectangle)
    if len(c) < 4:
        return 1.0, 1.0
    a, b = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
    return max(a, b), min(a, b)


def era(area, corners, gap, sheds, floors) -> str:
    """When a neighbourhood of detached houses was probably built, from the medians of its houses.

    Tried on ten American places from 1915 to 2010. Garages of their own in the yard went out of use around 1960, and
    houses have been growing ever since."""
    if sheds > 0.15:
        return "old" if gap < 4.0 or floors >= 1.5 else "postwar"
    return "estate" if area > 215 else "ranch" if area > 165 else "postwar"


def small_homes(w: World) -> None:
    """Outbuildings are not much more frequent than houses. Where the map is full of small buildings that nobody has classified, people
    live in them: they become houses, and `yards` does not make garages of them."""
    tiny = [b for b in w.buildings if b.kind in ("house", "shed") and not b.known and not b.special and not b.parent and 12 <= b.poly.area < 95]
    large = [b.poly.centroid for b in w.buildings if b.kind != "shed" and not b.parent and b.poly.area >= 95]
    if len(tiny) < 12:
        return
    small, large = shapely.STRtree([b.poly.centroid for b in tiny]), shapely.STRtree(large) if large else None
    for b in tiny:
        spot = b.poly.centroid
        around = len(small.query(spot, predicate="dwithin", distance=60.0))
        if around >= 10 and around > 2 * (len(large.query(spot, predicate="dwithin", distance=60.0)) if large else 0):
            b.kind, b.dwelling = "house", True
            if not b.height_known:
                b.height = max(b.height, 3.2 * b.floors)


def settle(w: World) -> None:
    small_homes(w)
    homes = [b for b in w.buildings if b.kind in ("house", "apartments") and not b.special and not b.parent and b.min_height == 0 and b.poly.area > 35]
    if not homes:
        return
    polys = [b.poly for b in homes]
    tree, area = shapely.STRtree(polys), np.array([p.area for p in polys])
    side = np.array([_sides(p) for p in polys])
    corners = np.array([len(p.simplify(0.6).exterior.coords) - 1 for p in polys])
    alike = lambda i, j, by: bool(abs(area[i] / area[j] - 1) < by and (np.abs(side[i] / side[j] - 1) < by).all() and homes[i].kind == homes[j].kind)

    a, b = tree.query(polys, predicate="dwithin", distance=0.35)
    rows = _groups(len(homes), [(i, j) for i, j in zip(a, b) if i < j and alike(i, j, 0.13)])
    a, b = tree.query(polys, predicate="dwithin", distance=70.0)
    models = _groups(len(homes), [(i, j) for i, j in zip(a, b) if i < j and abs(corners[i] - corners[j]) < 2 and alike(i, j, 0.045)])
    size = np.bincount(rows, minlength=len(homes))
    for i, h in enumerate(homes):
        first = homes[rows[i]]
        if size[rows[i]] > 1 and not h.family:
            h.family = "row" + first.id
        h.model = homes[models[i]].id
    for r in np.flatnonzero(size > 1):                       # one row, one height
        row = [homes[i] for i in np.flatnonzero(np.array(rows) == r)]
        height = float(np.median([h.height for h in row]))
        for h in row:
            if h.scan is None and abs(h.height - height) < 2.5:
                h.height, h.floors = height, max(set(o.floors for o in row), key=[o.floors for o in row].count)

    # the neighbourhood of every house
    small = [b.poly.centroid for b in w.buildings if b.kind == "shed" and 10 < b.poly.area < 80]
    yard = shapely.STRtree(small) if small else None
    middle = np.array([p.centroid.coords[0] for p in polys])
    spots = shapely.STRtree(shapely.points(middle))
    who, other = spots.query(shapely.points(middle), predicate="dwithin", distance=NEAR)
    near = np.split(other, np.searchsorted(who, np.arange(1, len(homes))))
    close, far = tree.query_nearest(polys, exclusive=True, all_matches=False, return_distance=True) if len(homes) > 1 else (np.zeros((2, 0), int), np.zeros(0))
    gap = np.full(len(homes), 20.0)
    gap[close[0]] = far
    cells, bigger = {}, 1.0 if -170 < w.lon0 < -50 else 1.4  # houses elsewhere are smaller than American ones of their time
    for i, h in enumerate(homes):
        cell = tuple((middle[i] // 60).astype(int))          # neighbours in the same corner get the same answer
        if cell not in cells:
            n = near[i]
            sheds = len(yard.query(shapely.Point(middle[i]), predicate="dwithin", distance=NEAR)) / len(n) if yard else 0.0
            cells[cell] = era(np.median(area[n]) * bigger, np.median(corners[n]), np.median(gap[n]), sheds, np.median([homes[k].floors for k in n]))
        h.era = cells[cell]
