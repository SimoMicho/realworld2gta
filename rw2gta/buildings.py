"""Procedural buildings from real footprints (first version: facade textures and roof shapes)."""
from __future__ import annotations

import zlib

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from .mesh import MeshBuilder, triangulate
from .textures import SIZE, noise, rng_for, tint
from .world import Building, World

BAY, FLOOR = 3.4, 3.2
WALLS = {
    "house": [(214, 208, 194), (176, 188, 190), (196, 178, 142), (150, 162, 140), (226, 224, 218), (142, 92, 76)],
    "apartments": [(168, 104, 82), (198, 186, 164), (134, 120, 108), (178, 170, 160)],
    "commercial": [(156, 88, 66), (190, 176, 150), (120, 112, 106), (204, 196, 182)],
    "office": [(150, 158, 164), (112, 122, 132), (186, 184, 176)],
    "industrial": [(150, 154, 152), (128, 138, 146), (170, 160, 142)],
    "civic": [(192, 182, 160), (160, 100, 80), (206, 200, 188)],
    "religious": [(210, 204, 192), (150, 142, 130)],
    "shed": [(160, 150, 134), (134, 126, 116)],
}
ROOFS = [(74, 72, 72), (96, 78, 66), (110, 104, 98), (70, 82, 84)]


def facade_texture(name: str) -> np.ndarray:
    """One bay by one floor: wall with a framed window, or a storefront for *_g."""
    _, kind, idx, part = name.split("_")
    r = rng_for(name)
    n = noise(r)
    img = tint(WALLS[kind][int(idx)], n, 0.10)
    if kind == "house":
        img[::16] *= 0.8                                     # clapboard
    elif WALLS[kind][int(idx)][0] - WALLS[kind][int(idx)][2] > 45:
        img[::12] *= 0.82                                    # brick courses
        for row in range(0, SIZE, 12):
            img[row:row + 12, (row // 12 % 2) * 12::24] *= 0.86
    if part != "blank":
        shop = part == "g" and kind in ("commercial", "office", "civic")
        x0, x1, y0, y1 = (20, 236, 60, 232) if shop else ((0, 256, 70, 200) if kind == "office" else (78, 178, 62, 194))
        img[y0 - 8:y1 + 10, max(0, x0 - 8):x1 + 8] = np.array((222, 218, 208)) if kind != "office" else (92, 96, 100)
        glass = np.linspace(1.25, 0.75, y1 - y0)[:, None, None] * np.array((58, 72, 84))
        img[y0:y1, x0:x1] = glass
        img[y0:y1, (x0 + x1) // 2 - 3:(x0 + x1) // 2 + 3] = (206, 204, 198) if kind != "office" else (80, 84, 88)
        img[(y0 + y1) // 2 - 3:(y0 + y1) // 2 + 3, x0:x1] *= 1.5
    return np.clip(img, 0, 255).astype(np.uint8)


def roof_texture(name: str) -> np.ndarray:
    r = rng_for(name)
    img = tint(ROOFS[int(name.split("_")[1][:-1])], noise(r), 0.2)
    if name.endswith("s"):
        for row in range(0, SIZE, 16):
            img[row:row + 2] *= 0.65
    return np.clip(img, 0, 255).astype(np.uint8)


def base_z(w: World, poly) -> tuple[float, float]:
    c = np.asarray(poly.exterior.coords)[:, :2]
    z = w.height(c[:, 0], c[:, 1])
    return float(z.min()), float(z.max())


def _walls(mb, poly, z0, z1, mat, floors):
    for ring in (poly.exterior, *poly.interiors):
        c = np.asarray(ring.coords)[:, :2]
        for a, b in zip(c[:-1], c[1:]):
            ln = float(np.hypot(*(b - a)))
            if ln < 0.05:
                continue
            bays = max(1, round(ln / BAY)) if ln > 1.8 else 0
            fh = (z1 - z0) / floors
            for f in range(floors):
                m = mat + ("_blank" if not bays else "_g" if f == 0 else "_u")
                za, zb = z0 + f * fh, z0 + (f + 1) * fh
                mb.quad(m, (*a, za), (*b, za), (*b, zb), (*a, zb), (0, 1), (max(bays, ln / BAY if not bays else 1), 0),
                        collide="CONCRETE")


def build_one(w: World, b: Building, mb: MeshBuilder) -> None:
    h = zlib.crc32(b.id.encode())
    poly = orient(b.poly.simplify(0.15), 1.0)
    if poly.is_empty or poly.geom_type != "Polygon":
        return
    lo, hi = base_z(w, poly)
    kind = b.kind
    mat = f"fac_{kind}_{h % len(WALLS[kind])}"
    pitched = kind in ("house", "shed", "religious") and len(poly.exterior.coords) == 5 and b.roof_shape != "flat"
    rect = poly.minimum_rotated_rectangle if pitched else None
    pitched = pitched and poly.area > 0.88 * rect.area
    c = np.asarray(poly.exterior.coords)[:4, :2] if pitched else None
    roof_h = min(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))) * 0.35 if pitched else 0.0
    roof_h = min(roof_h, b.height * 0.45)
    eave = hi + max(2.3, b.height - roof_h)
    floors = max(1, min(b.floors, round((eave - hi) / 2.6)))
    if hi - lo > 0.05:                                          # plinth on sloping ground
        _plinth(mb, poly, lo - 0.4, hi, mat)
    _walls(mb, poly, hi, eave, mat, floors)
    roof = f"roof_{(h >> 5) % len(ROOFS)}"
    if pitched:
        if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
            c = np.roll(c, -1, axis=0)
        p = [np.array((*q, eave)) for q in c]                    # p0->p1 and p2->p3 are the long sides
        r0, r1 = (p[0] + p[3]) / 2 + (0, 0, roof_h), (p[1] + p[2]) / 2 + (0, 0, roof_h)
        hip = (h >> 9) % 3 == 0
        if hip:
            d = (r1 - r0) * min(0.35, 0.5 * np.linalg.norm(p[3] - p[0]) / max(np.linalg.norm(r1 - r0), 0.1))
            r0, r1 = r0 + d, r1 - d
        s = lambda a, bb: float(np.linalg.norm(bb - a))
        ln, sl = s(p[0], p[1]) / 4, s(p[0], (r0 + r1) / 2) / 4
        mb.quad(roof + "s", p[0], p[1], r1, r0, (0, sl), (ln, 0), collide="ROOF_TILE")
        mb.quad(roof + "s", p[2], p[3], r0, r1, (0, sl), (ln, 0), collide="ROOF_TILE")
        for a, bb, r in ((p[1], p[2], r1), (p[3], p[0], r0)):
            mb.add(roof + "s" if hip else mat + "_blank", [a, bb, r], [(0, 1), (s(a, bb) / BAY, 1), (s(a, bb) / BAY / 2, 0)],
                   [(0, 1, 2)], collide="ROOF_TILE")
    else:
        parapet = 0.7 if kind != "house" else 0.15
        _plinth(mb, poly, eave, eave + parapet, mat)
        inner = poly.buffer(-0.3, join_style="mitre")
        top = poly.difference(inner)
        for g, z, m in ((top, eave + parapet, mat + "_blank"), (inner, eave, roof + "f")):
            for part in shapely.get_parts(g):
                xy, tris = triangulate(part)
                mb.add(m, np.column_stack((xy, np.full(len(xy), z))), xy / 5, tris, collide="ROOF_FELT")
        for part in shapely.get_parts(inner):
            if part.geom_type == "Polygon":
                rev = orient(part, -1.0)
                _plinth(mb, rev, eave, eave + parapet, mat)


def _plinth(mb, poly, z0, z1, mat):
    for ring in (poly.exterior, *poly.interiors):
        c = np.asarray(ring.coords)[:, :2]
        for a, b in zip(c[:-1], c[1:]):
            ln = float(np.hypot(*(b - a)))
            if ln > 0.02:
                mb.quad(mat + "_blank", (*a, z0), (*b, z0), (*b, z1), (*a, z1), (0, (z1 - z0) / FLOOR), (ln / BAY, 0),
                        collide="CONCRETE")


def build(w: World, tiles, progress=lambda *_: None) -> list[MeshBuilder]:
    out = [MeshBuilder() for _ in tiles]
    tree = shapely.STRtree(tiles)
    for i, b in enumerate(w.buildings):
        if i % 100 == 0:
            progress("Building houses and shops", i / max(1, len(w.buildings)))
        hit = tree.query(b.poly.representative_point(), predicate="within")
        if len(hit):
            build_one(w, b, out[hit[0]])
    return out
