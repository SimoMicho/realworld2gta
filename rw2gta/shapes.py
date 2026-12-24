"""Small modelling kit for buildings: face collector, wall frames, boxes and walls with openings."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Polygon

from .facades import metres
from .mesh import MeshBuilder, triangulate


class Sink:
    """Collects flat convex faces and hands them to a MeshBuilder in one go, which is far faster than one by one.

    UVs are in metres and get divided by the size of the material; atlas UVs are ready-made.
    """

    def __init__(self):
        self.faces: dict[tuple[str, str | None], list] = {}
        self.meshes: list = []

    def face(self, mat, pts, uv, collide=None):
        """Convex polygon, counter-clockwise seen from outside."""
        self.faces.setdefault((mat, collide), []).append((pts, uv))

    def flush(self, mb: MeshBuilder):
        for (mat, collide), faces in self.faces.items():
            counts = np.array([len(p) for p, _ in faces])
            pos = np.array([q for p, _ in faces for q in p], float)
            uv = np.array([q for _, t in faces for q in t], float) / metres(mat)
            start = np.concatenate(([0], np.cumsum(counts)[:-1]))
            fan = np.concatenate([np.stack((start[counts > k + 1], start[counts > k + 1] + k, start[counts > k + 1] + k + 1), 1)
                                  for k in range(1, counts.max() - 1)])
            mb.add(mat, pos, uv, fan, collide=collide)
        for mat, collide, pos, uv, tris in self.meshes:
            mb.add(mat, pos, np.asarray(uv) / metres(mat), tris, collide=collide)


class Frame:
    """Local axes of a wall seen from outside: s to the right, z up, d towards the viewer."""

    def __init__(self, sink: Sink, a, b, z: float):
        self.sink, self.z = sink, z
        self.a = (float(a[0]), float(a[1]))
        dx, dy = float(b[0]) - self.a[0], float(b[1]) - self.a[1]
        self.length = math.hypot(dx, dy)
        self.u = (dx / self.length, dy / self.length)
        self.n = (self.u[1], -self.u[0])

    def at(self, s, z, d=0.0):
        return (self.a[0] + self.u[0] * s + self.n[0] * d, self.a[1] + self.u[1] * s + self.n[1] * d, self.z + z)

    def quad(self, mat, p0, p1, p2, p3, uv=None, collide=None):
        """Four (s, z, d) corners; `uv` is an atlas cell (u0, v0, u1, v1) or None for metres."""
        pts = (p0, p1, p2, p3)
        if uv is not None:
            u0, v0, u1, v1 = uv
            t = ((u0, v1), (u1, v1), (u1, v0), (u0, v0))
        elif p0[1] == p1[1] == p2[1]:                        # lying flat
            t = [(p[0], p[2]) for p in pts]
        elif p0[0] == p1[0] == p2[0]:                        # facing along the wall
            t = [(p[2], -p[1]) for p in pts]
        else:
            t = [(p[0], -p[1]) for p in pts]
        self.sink.face(mat, [self.at(*p) for p in pts], t, collide)

    def front(self, mat, s0, z0, s1, z1, d=0.0, uv=None, collide=None):
        self.quad(mat, (s0, z0, d), (s1, z0, d), (s1, z1, d), (s0, z1, d), uv, collide)

    def box(self, mat, s0, z0, d0, s1, z1, d1, faces="flrtb", collide=None):
        """Faces: f front, k back, l left, r right, t top, b bottom."""
        q = self.quad
        if "f" in faces:
            q(mat, (s0, z0, d1), (s1, z0, d1), (s1, z1, d1), (s0, z1, d1), None, collide)
        if "k" in faces:
            q(mat, (s1, z0, d0), (s0, z0, d0), (s0, z1, d0), (s1, z1, d0), None, collide)
        if "r" in faces:
            q(mat, (s1, z0, d1), (s1, z0, d0), (s1, z1, d0), (s1, z1, d1), None, collide)
        if "l" in faces:
            q(mat, (s0, z0, d0), (s0, z0, d1), (s0, z1, d1), (s0, z1, d0), None, collide)
        if "t" in faces:
            q(mat, (s0, z1, d1), (s1, z1, d1), (s1, z1, d0), (s0, z1, d0), None, collide)
        if "b" in faces:
            q(mat, (s0, z0, d0), (s1, z0, d0), (s1, z0, d1), (s0, z0, d1), None, collide)

    def wall(self, mat, outline, holes=(), collide=None):
        """Wall face in (s, z) with openings cut out, triangulated without T-junctions (those sparkle in game)."""
        outline = [p for i, p in enumerate(outline) if math.dist(p, outline[i - 1]) > 2e-3]
        if len(outline) < 3:
            return
        if not holes and len(outline) == 4:
            pts = [(s, z, 0.0) for s, z in outline]
            self.sink.face(mat, [self.at(*p) for p in pts], [(s, -z) for s, z in outline], collide)
            return
        xy, tris = triangulate(Polygon(outline, holes))
        if len(tris):
            self.sink.meshes.append((mat, collide, [self.at(s, z) for s, z in xy], xy * (1, -1), tris))


def arch(s0, z0, s1, z1, rise, steps=6):
    """Outline of an opening with a segmental or round head, counter-clockwise."""
    if rise <= 0:
        return [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]
    m, half = (s0 + s1) / 2, (s1 - s0) / 2
    head = [(m + half * math.cos(t), z1 - rise + rise * math.sin(t)) for t in np.linspace(0, math.pi, steps + 1)]
    return [(s0, z0), (s1, z0), *head]


def offset(ring: np.ndarray, d) -> np.ndarray:
    """Move the edges of a ring (N, 2) outwards by d (scalar or one value per edge) with mitred corners."""
    nxt = np.roll(ring, -1, 0) - ring
    n = np.column_stack((nxt[:, 1], -nxt[:, 0])) / np.maximum(np.hypot(*nxt.T), 1e-9)[:, None]
    d = np.broadcast_to(np.asarray(d, float), len(ring))
    out = np.empty_like(ring)
    for i in range(len(ring)):
        a, b, da, db = n[i - 1], n[i], d[i - 1], d[i]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 0.26:                                  # nearly straight or folded back
            m = a + b
            m = m / max(np.hypot(*m), 0.3)
            out[i] = ring[i] + m * (da + db) / 2
        else:
            out[i] = ring[i] + ((da * b[1] - db * a[1]) / det, (db * a[0] - da * b[0]) / det)
    return out


def offset_ok(ring, d) -> np.ndarray | None:
    """offset(), or None when the ring collapses or folds."""
    out = offset(ring, d)
    keep = ((np.roll(out, -1, 0) - out) * (np.roll(ring, -1, 0) - ring)).sum(1) > 0
    return out if keep.all() and Polygon(out).is_valid else None


def ring_box(sink: Sink, mat, inner, outer, z0, z1, faces="ftb", collide=None):
    """Horizontal moulding between two rings of equal length: cornices, copings, floor bands."""
    run = 0.0
    for i in range(len(outer)):
        j = (i + 1) % len(outer)
        a, b, c, d = outer[i], outer[j], inner[j], inner[i]
        ln = float(np.hypot(*(b - a)))
        if ln < 0.02 or np.abs(a - d).max() + np.abs(b - c).max() < 1e-6:
            continue
        uv = [(run, 0.0), (run + ln, 0.0)]
        depth = float(np.hypot(*(a - d)))
        if "f" in faces:
            sink.face(mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [*uv, (run + ln, z0 - z1), (run, z0 - z1)], collide)
        if "k" in faces:
            sink.face(mat, [(*c, z0), (*d, z0), (*d, z1), (*c, z1)], [*uv, (run + ln, z0 - z1), (run, z0 - z1)], collide)
        for face, z, ring in (("t", z1, (a, b, c, d)), ("b", z0, (d, c, b, a))):
            if face in faces:
                v = (0.0, depth) if face == "t" else (depth, 0.0)
                sink.face(mat, [(*p, z) for p in ring], [(run, v[0]), (run + ln, v[0]), (run + ln, v[1]), (run, v[1])], collide)
        run += ln


def flat_face(sink: Sink, mat, poly, z, collide=None, up=True):
    """Horizontal polygon."""
    xy, tris = triangulate(poly)
    if len(tris):
        z = np.broadcast_to(z(xy) if callable(z) else z, len(xy))
        sink.meshes.append((mat, collide, np.column_stack((xy, z)), xy, tris if up else tris[:, ::-1]))


