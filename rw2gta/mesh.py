"""Numpy mesh accumulator shared by every generator module."""
from __future__ import annotations

import numpy as np
import shapely


class MeshBuilder:
    """Collects triangles per material in local world coordinates (metres).

    Triangles are counter-clockwise seen from outside. `collide` names the GTA
    collision material (fivefury BoundMaterialType) or None for visual-only geometry.
    """

    def __init__(self):
        self.parts: dict[tuple[str, str | None], list] = {}

    def add(self, material: str, pos, uv, tris, normals=None, color=(1.0, 1.0, 1.0, 1.0), collide="CONCRETE"):
        pos = np.asarray(pos, float).reshape(-1, 3)
        tris = np.asarray(tris, int).reshape(-1, 3)
        if not len(tris):
            return
        uv = np.asarray(uv, float).reshape(-1, 2)
        if normals is None:
            a, b, c = (pos[tris[:, i]] for i in range(3))
            fn = np.cross(b - a, c - a)
            normals = np.zeros_like(pos)
            for i in range(3):
                np.add.at(normals, tris[:, i], fn)
        normals = np.asarray(normals, float).reshape(-1, 3)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        color = np.broadcast_to(np.asarray(color, float), (len(pos), 4))
        self.parts.setdefault((material, collide), []).append((pos, uv, normals, color, tris))

    def quad(self, material, p0, p1, p2, p3, uv0=(0, 0), uv1=(1, 1), **kw):
        """Quad p0..p3 counter-clockwise from bottom-left; uv0 bottom-left, uv1 top-right."""
        (u0, v0), (u1, v1) = uv0, uv1
        self.add(material, [p0, p1, p2, p3], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], [(0, 1, 2), (0, 2, 3)], **kw)

    def merged(self):
        """Yield (material, collide, pos, uv, normals, colors, tris)."""
        for (mat, col), items in self.parts.items():
            off, tri = 0, []
            for it in items:
                tri.append(it[4] + off)
                off += len(it[0])
            yield (mat, col, *(np.concatenate([it[k] for it in items]) for k in range(4)), np.concatenate(tri))

    def extend(self, other: "MeshBuilder"):
        for k, v in other.parts.items():
            self.parts.setdefault(k, []).extend(v)

    @property
    def triangle_count(self) -> int:
        return sum(len(it[4]) for v in self.parts.values() for it in v)


def triangulate(poly) -> tuple[np.ndarray, np.ndarray]:
    """Constrained Delaunay triangulation of a polygon: (unique xy, ccw triangles)."""
    if poly.is_empty or poly.area < 1e-6:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    geoms = ()
    for grid in (0.0, 0.001, 0.01):                          # outlines that touch themselves are cleaned up first
        try:
            geoms = shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.set_precision(poly.buffer(0), grid) if grid else poly))
            break
        except shapely.errors.GEOSException:
            continue
    if not len(geoms):
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    c = shapely.get_coordinates(geoms).reshape(-1, 4, 2)[:, :3]
    area = (
        (c[:, 1, 0] - c[:, 0, 0]) * (c[:, 2, 1] - c[:, 0, 1]) - (c[:, 1, 1] - c[:, 0, 1]) * (c[:, 2, 0] - c[:, 0, 0]))
    c = c[np.abs(area) > 1e-6]
    area = area[np.abs(area) > 1e-6]
    c[area < 0] = c[area < 0][:, ::-1]
    xy, inv = np.unique(np.round(c.reshape(-1, 2), 4), axis=0, return_inverse=True)
    tris = inv.reshape(-1, 3)
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return xy, tris[ok]
