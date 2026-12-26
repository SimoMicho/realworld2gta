"""Shopping centres, supermarkets and other shops behind a car park.

Their customers come from the car park, not from the street: the walls towards it get the shop fronts. And however high they
are, they have one storey. Both follow from the map (businesses, land use, parking aisles), for every place alike.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .world import Building, World

DEEP, BAYS = 45.0, 8.0           # how far from a wall its car park reaches; an aisle with the cars on one side of it
LEAST = 0.25                     # share of the ground before a wall that has to be parking
WALK_UP = 12.0                   # a wall towards the car park counts like one this far from a street
CENTRE = 4                       # from this many businesses on a building has a front for each of them


class Lots:
    """Where customers park."""

    def __init__(self, w: World):
        grounds = [a.poly for a in w.areas if a.cls == "parking"]
        grounds += [LineString(r.line).buffer(BAYS, cap_style="flat") for r in w.roads if r.subclass == "parking_aisle" and not r.tunnel and len(r.line) > 1]
        self.grounds = np.array([g if g.is_valid else g.buffer(0) for g in grounds], object)
        self.tree = shapely.STRtree(self.grounds)

    def before(self, a, b, n) -> float:
        """Share of the ground in front of a wall that is parking."""
        zone = Polygon([a + n, b + n, b + n * DEEP, a + n * DEEP])
        hit = self.tree.query(zone, predicate="intersects")
        return unary_union([self.grounds[i].intersection(zone) for i in hit]).area / zone.area if len(hit) else 0.0


def customers(b: Building, kind: str) -> bool:
    """Shops, and not a gas station or a workshop, which have rules of their own."""
    return kind == "commercial" and not b.parent and b.use not in ("fuel", "garage") and bool(b.shops or b.trade)


def face(lots: Lots, b: Building, kind: str, edges) -> bool:
    """Give the walls towards the car park the rank of walls on a street. False if there are none."""
    if not customers(b, kind) or not len(lots.grounds):
        return False
    normal = lambda e: np.array(((e.b - e.a)[1], -(e.b - e.a)[0])) / e.length
    walls = [(e, normal(e)) for e in edges if e.length > 5 and e.blank < 1]
    walls = [(e, n, share) for e, n in walls if (share := lots.before(e.a, e.b, n)) > LEAST]
    if not walls:
        return False
    votes = [0] * len(walls)                                 # deliveries come from behind, where cars may be parked as well
    lines = [LineString((e.a, e.b)) for e, _, _ in walls]
    for x, y, _ in b.shops:
        votes[min(range(len(walls)), key=lambda i: lines[i].distance(Point(x, y)))] += 1
    seen = [2 if e.street < 60 else 1 for e, _, _ in walls]  # in doubt the front is what one sees from the street
    worth = lambda k: sum(s * e.length * (1 + votes[i]) * seen[i] for i, (e, n, s) in enumerate(walls) if n @ walls[k][1] > 0.8)
    main = walls[max(range(len(walls)), key=worth)][1]
    round_ = -0.3 if b.poly.area < 700 else 0.5              # a pavilion in the middle of its car park has windows on three sides
    for e, n, _ in walls:
        if n @ main > round_:
            e.street = min(e.street, WALK_UP)
    return True


def hall(b: Building, kind: str, edges, lot: bool) -> bool:
    """One high storey under a wide roof. Shops in a row of old houses have flats or offices above them and are none."""
    if not customers(b, kind) or b.counted and b.floors > 1 or b.height > 10.5 or min(b.height, 20) < 4.2:
        return False
    if b.height > 6.5 and b.poly.area < 1200 and len(b.shops) < CENTRE:      # a bank or a restaurant with an upper storey
        return False
    if any(e.blank > 1 and e.length > 6 for e in edges) and b.poly.area < 1500:
        return False
    return b.poly.area > (450 if lot else 1200) and 2 * b.poly.area / b.poly.length > 6


def units(plan, edge, wide: float) -> list[tuple[float, float]] | None:
    """Fronts along a wall of a hall: one for each business, wide ones for few of them. None for all other buildings."""
    if not plan.hall:
        return None
    ln, shops = edge.length, plan.b.shops
    n = max(1, round(ln / wide)) if len(shops) >= CENTRE else max(1, len(edge.shops), round(ln / 30))
    cuts = [ln * i / n for i in range(n + 1)]
    anchors = [s for s, use in edge.shops if use in ("supermarket", "cinema", "store")] if len(shops) >= CENTRE else []
    taken = {min(n - 1, int(s / ln * n)) for s, use in edge.shops if use not in ("supermarket", "cinema", "store")}
    drop = set()
    for s in anchors:                                        # a supermarket takes the fronts beside it, as far as they are free
        k = min(n - 1, int(s / ln * n))
        for step in (1, -1):
            for i in range(1, 3):
                j = k + step * i
                if not 0 <= j < n or j in taken:
                    break
                drop.add(j if step > 0 else j + 1)
        taken |= {k + i for i in (-2, -1, 0, 1, 2)}
    cuts = [c for i, c in enumerate(cuts) if i not in drop]
    return list(zip(cuts[:-1], cuts[1:]))
