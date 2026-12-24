"""Barges and houseboats. Maps list moored boats as buildings; on land's terms they would become houses on a rock."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from .shapes import Frame, Sink
from .world import Building, World

HULLS = ("metal_grey", "metal_green", "metal_blue")
DECK, KEEL = 1.0, -0.6                                        # above and below the water


def afloat(w: World, b: Building, piers) -> bool:
    """Long narrow buildings in open water that no pier carries."""
    if b.poly.intersection(w.water).area < 0.7 * b.poly.area or any(p.intersects(b.poly) for p in piers):
        return False
    long, wide = _size(b)
    return 3 < wide < 14 and long > max(2.8 * wide, 12)


def _size(b: Building) -> tuple[float, float]:
    c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(b.poly))
    sides = np.hypot(*np.diff(c[:3], axis=0).T)
    return float(sides.max()), float(sides.min())


def draw(sink: Sink, w: World, b: Building) -> None:
    """Hull with a pointed bow, a deck, and a long cabin with a row of windows."""
    c = shapely.get_coordinates(orient(shapely.minimum_rotated_rectangle(b.poly), 1.0))[:4]
    if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
        c = np.roll(c, -1, 0)
    along, across = c[1] - c[0], c[3] - c[0]
    at = lambda s, t: c[0] + along * s + across * t
    x, y = b.poly.centroid.coords[0]
    level = float(np.nan_to_num(w.sample(w.water_z, x, y)))
    number = int(abs(x) * 7 + abs(y) * 13)
    hull = [at(0.03, 0.0), at(0.86, 0.0), at(0.95, 0.2), at(1.0, 0.5), at(0.95, 0.8), at(0.86, 1.0), at(0.03, 1.0), at(0.0, 0.85), at(0.0, 0.15)]
    paint = "b_w_" + HULLS[number % len(HULLS)]
    for a, e in zip(hull, hull[1:] + hull[:1]):
        f = Frame(sink, a, e, level)
        f.front(paint, 0, KEEL, f.length, DECK, collide="METAL_SOLID_MEDIUM")
        f.front("b_t_white", 0, DECK - 0.18, f.length, DECK, 0.03)
    flat = lambda mat, ring, z: sink.face(mat, [(*p, level + z) for p in ring], [(p[0] / 3, p[1] / 3) for p in ring], "WOOD_SOLID_MEDIUM")
    flat("planks", hull, DECK)
    cabin = [at(0.1, 0.16), at(0.74, 0.16), at(0.74, 0.84), at(0.1, 0.84)]
    high = DECK + min(max(b.height - 1.2, 2.3), 2.6)
    for a, e in zip(cabin, cabin[1:] + cabin[:1]):
        f = Frame(sink, a, e, level)
        f.front("b_w_siding_white", 0, DECK, f.length, high, collide="CONCRETE")
        n = int(f.length // 2.2)
        for i in range(n):
            m = f.length * (i + 0.5) / n
            f.front("b_t_white", m - 0.62, DECK + 0.8, m + 0.62, DECK + 1.75, 0.02)
            f.front("b_t_dark", m - 0.54, DECK + 0.88, m + 0.54, DECK + 1.67, 0.035)
        f.front("b_t_white", 0, high - 0.14, f.length, high, 0.05)
    flat("b_t_grey", cabin, high)
