"""Pitched roofs from footprints.

A footprint is squared up and covered with rectangles; every rectangle gets its own roof and the
smaller ones run into the main one, which is how L and T shaped houses are really built. Irregular
quadrilaterals use the same code with skewed corners. Other outlines get a "sheet": a gable or
single slope laid over the outline, with the walls rising to meet it.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, Polygon
from shapely.ops import split

from .shapes import Frame, Sink, arch, flat_face, offset

THICK = 0.14


@dataclasses.dataclass
class Wing:
    """Roof over a quadrilateral. a0-a1 is the +d side and b0-b1 the -d side, the ridge runs from 0 to 1."""
    a0: np.ndarray
    a1: np.ndarray
    b0: np.ndarray
    b1: np.ndarray
    ends: tuple[str, str]                                    # gable | hip | halfhip | inside
    rise: float
    drop: float = 0.0
    party: tuple[bool, bool] = (False, False)                # ends that touch a neighbour: no overhang

    @property
    def length(self):
        return float(np.linalg.norm((self.a1 + self.b1 - self.a0 - self.b0) / 2))

    @property
    def half(self):
        return float(np.linalg.norm((self.a0 + self.a1 - self.b0 - self.b1) / 4))

    def at(self, s, d):
        t, r = s / self.length, (d / self.half + 1) / 2
        return (1 - t) * ((1 - r) * self.b0 + r * self.a0) + t * ((1 - r) * self.b1 + r * self.a1)


# ---------------------------------------------------------------- footprint to rectangles

def square_up(ring: np.ndarray, tolerance=0.07):
    """(corners in a turned frame, angle) of the right-angled outline closest to `ring`, or None."""
    e = np.roll(ring, -1, 0) - ring
    ln, ang = np.hypot(*e.T), np.arctan2(e[:, 1], e[:, 0])
    a = np.angle((ln * np.exp(4j * ang)).sum()) / 4          # length-weighted direction modulo 90 degrees
    turn = np.array(((math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))))
    p = ring @ turn.T
    e = np.roll(p, -1, 0) - p
    flat = np.abs(e[:, 0]) > np.abs(e[:, 1])
    first = next((i for i in range(len(p)) if flat[i] != flat[i - 1]), None)
    if first is None:
        return None
    runs = []
    for k in range(len(p)):
        i = (first + k) % len(p)
        w, c = ln[i], (p[i] + p[(i + 1) % len(p)])[1 if flat[i] else 0] / 2
        if runs and runs[-1][0] == flat[i]:
            _, w0, c0 = runs[-1]
            runs[-1] = (flat[i], w0 + w, (c0 * w0 + c * w) / (w0 + w))
        else:
            runs.append((flat[i], w, c))
    if len(runs) < 4 or len(runs) % 2:
        return None
    out = np.array([(runs[i - 1][2], runs[i][2]) if runs[i][0] else (runs[i][2], runs[i - 1][2]) for i in range(len(runs))])
    old, new = Polygon(p), Polygon(out)
    if not new.is_valid or not new.exterior.is_ccw or old.symmetric_difference(new).area > tolerance * old.area:
        return None
    return out, a


def rectangles(corners: np.ndarray, most=5):
    """Cover a right-angled outline with its largest inscribed rectangles (x0, y0, x1, y1), biggest first."""
    xs, ys = (v[np.diff(v, prepend=-np.inf) > 0.05] for v in (np.unique(corners[:, 0]), np.unique(corners[:, 1])))
    mx, my = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    inside = contains_xy(Polygon(corners), *np.meshgrid(mx, my, indexing="ij"))
    size = np.diff(xs)[:, None] * np.diff(ys)[None]
    if len(mx) * len(my) > 6000:                             # a cathedral, not a house
        return []
    boxes = []
    for i0 in range(len(mx)):
        open_ = np.ones(len(my), bool)
        for i1 in range(i0 + 1, len(mx) + 1):                # only the longest runs can be the largest rectangles
            open_ &= inside[i1 - 1]
            if not open_.any():
                break
            step = np.flatnonzero(np.diff(open_, prepend=False, append=False))
            boxes += [(i0, j0, i1, j1) for j0, j1 in step.reshape(-1, 2)]
    boxes, left, out = np.array(boxes, int).reshape(-1, 4), inside.copy(), []
    i0, j0, i1, j1 = boxes.T

    def area(values):
        t = np.pad(values.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return t[i1, j1] - t[i0, j1] - t[i1, j0] + t[i0, j0]
    whole, total = area(size), size[inside].sum()
    while len(out) < most and len(boxes):
        gain = area(size * left)
        k = max(np.flatnonzero(gain > gain.max() - 1e-6), key=lambda n: whole[n])
        if gain[k] < 0.02 * total:
            break
        a, b, c, d = boxes[k]
        left[a:c, b:d] = False
        out.append((xs[a], ys[b], xs[c], ys[d]))
    return out


def _rect_wing(r, along_x, ends, rise, drop, back):
    x0, y0, x1, y1 = r
    c = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] if along_x else [(x1, y0), (x1, y1), (x0, y0), (x0, y1)]
    return Wing(*(back @ np.array(q, float) for q in c), ends, rise, drop)


def wings(ring: np.ndarray, pitch: float, end: str, max_rise: float, ridge=None):
    """(squared footprint ring, wings) or None. `ridge` is a wanted ridge direction (unit vector)."""
    if len(ring) == 4:
        s = [np.linalg.norm(ring[(i + 1) % 4] - ring[i]) for i in range(4)]
        k = 0 if s[0] + s[2] >= s[1] + s[3] else 1
        if ridge is not None:
            e = [(ring[(i + 1) % 4] - ring[i]) / s[i] for i in (0, 1)]
            k = 0 if abs(e[0] @ ridge) >= abs(e[1] @ ridge) else 1
        q = np.roll(ring, -k, 0)
        w = Wing(q[0], q[1], q[3], q[2], (end, end), 0.0)
        if w.half < 0.6 or min(s) < 0.15 * max(s):
            return None
        w.rise = min(w.half * pitch, max_rise)
        return ring, [_fit_ends(w)]
    sq = square_up(ring)
    if sq is None:
        return None
    corners, a = sq
    back = np.array(((math.cos(a), -math.sin(a)), (math.sin(a), math.cos(a))))
    rects = rectangles(corners)
    if not rects:
        return None
    m = rects[0]
    mx = (m[2] - m[0]) >= (m[3] - m[1])
    if ridge is not None:
        r = back.T @ ridge
        if max(m[2] - m[0], m[3] - m[1]) < 1.7 * min(m[2] - m[0], m[3] - m[1]):
            mx = abs(r[0]) >= abs(r[1])
    half = (m[3] - m[1] if mx else m[2] - m[0]) / 2
    rise = min(half * pitch, max_rise)
    out = [_fit_ends(_rect_wing(m, mx, (end, end), rise, 0.0, back))]
    placed = [(mx, m)]
    for i, r in enumerate(rects[1:], 1):
        r = list(r)
        px, py = max(m[0] - r[0], r[2] - m[2]), max(m[1] - r[1], r[3] - m[3])
        along_x = px >= py
        ends = [end, end]
        lo, hi = (0, 2) if along_x else (1, 3)
        stop = (m[lo] + m[hi]) / 2 if along_x != mx else None  # run up to the main ridge
        side, far = 1 - lo, 3 - lo                            # across the ridge
        if r[side] < m[side] - 0.05 or r[far] > m[far] + 0.05:
            pass                                              # overlaps only a corner: needs its full length
        elif r[hi] <= m[hi] + 0.05:                           # sticks out on the low side only
            r[hi], ends[1] = stop if stop is not None else m[lo] + 0.4, "inside"
        elif r[lo] >= m[lo] - 0.05:
            r[lo], ends[0] = stop if stop is not None else m[hi] - 0.4, "inside"
        for other_x, q in placed:                            # two gables in one plane would overlap: keep the uncovered part
            if other_x == along_x and min(abs(q[lo] - r[lo]), abs(q[hi] - r[hi])) < 0.1 and q[side] < r[far] and q[far] > r[side] \
                    and q[lo] < r[lo] + 0.1 and q[hi] > r[hi] - 0.1:
                if q[side] <= r[side] + 0.05:
                    r[side] = q[far]
                elif q[far] >= r[far] - 0.05:
                    r[far] = q[side]
        if r[hi] - r[lo] < 0.5 or r[far] - r[side] < 0.5:
            continue
        placed.append((along_x, r))
        h = (r[3] - r[1] if along_x else r[2] - r[0]) / 2
        w = _rect_wing(r, along_x, tuple(ends), min(h * pitch * 0.96, rise * 0.97), 0.03 * i, back)
        out.append(_fit_ends(w))
    return corners @ back.T, out


def _fit_ends(w: Wing) -> Wing:
    """Hipped ends need room: fall back to gables when the ridge would vanish."""
    if w.length < w.half * (0.8 * w.ends.count("hip") + 0.45 * w.ends.count("halfhip")):
        w.ends = tuple("inside" if e == "inside" else "gable" for e in w.ends)
    return w


# ---------------------------------------------------------------- faces

def _profile(w: Wing, shape: str):
    """[(d, z)] from the eave to the ridge."""
    if shape in ("gambrel", "mansard"):
        k = 0.62
        return [(w.half, 0.0), (w.half * k, w.rise * 0.68), (0.0, w.rise)]
    if "halfhip" in w.ends:
        return [(w.half, 0.0), (w.half * 0.45, w.rise * 0.55), (0.0, w.rise)]
    return [(w.half, 0.0), (0.0, w.rise)]


def _inset(w: Wing, side: int, d: float) -> float:
    """How far the roof surface is pulled back from an end at distance d from the ridge line."""
    kind = w.ends[side]
    if kind == "hip":                                        # steeper on square plans, so the ridge ends meet in a point
        return (w.half - d) * min(1.0, w.length * 0.999 / w.half / w.ends.count("hip"))
    if kind == "halfhip":
        return max(0.0, w.half * 0.45 - d) * 0.8
    return 0.0


def wing(sink: Sink, w: Wing, z: float, roof: str, trim: str, shape="", over=0.4, rake=0.3, detail=True, collide=None,
         gable=None):
    """Roof skin of one wing; `gable(side, frame, outline)` is called to fill each gable wall."""
    z = z - w.drop
    prof = _profile(w, shape)
    slope = (prof[1][1] - prof[0][1]) / max(prof[0][0] - prof[1][0], 1e-6)
    skin = [(w.half + over, -over * slope), *prof[1:]] if over else prof
    grow = [0.0 if w.party[k] or w.ends[k] == "inside" else (over if w.ends[k] == "hip" else rake) for k in (0, 1)]

    def lo(d):
        return _inset(w, 0, min(d, w.half)) - (grow[0] if w.ends[0] != "hip" else max(0.0, d - w.half))

    def hi(d):
        return w.length - _inset(w, 1, min(d, w.half)) + (grow[1] if w.ends[1] != "hip" else max(0.0, d - w.half))

    def put(mat, pts, uv, c=None):
        sink.face(mat, [(*w.at(s, d), z + h) for s, d, h in pts], uv, c)

    run = 0.0
    for (d0, z0), (d1, z1) in zip(skin[:-1], skin[1:]):
        step = math.hypot(d0 - d1, z1 - z0)
        for sg in (1, -1):
            row = [(lo(d0), d0 * sg, z0), (hi(d0), d0 * sg, z0), (hi(d1), d1 * sg, z1), (lo(d1), d1 * sg, z1)]
            uv = [(p[0], -run if i < 2 else -run - step) for i, p in enumerate(row)]
            order = (0, 1, 2, 3) if sg > 0 else (1, 0, 3, 2)
            put(roof, [(row[i][0], row[i][1], row[i][2] + THICK) for i in order], [uv[i] for i in order], collide)
        for side, s0, s1, sg in ((1, hi(d0), hi(d1), 1), (0, lo(d0), lo(d1), -1)):
            if abs(_inset(w, side, min(d0, w.half)) - _inset(w, side, d1)) > 1e-6:       # hip face
                long = math.hypot(s1 - s0, z1 - z0)
                pts = [(s0, d0 * sg, z0), (s0, -d0 * sg, z0), (s1, -d1 * sg, z1), (s1, d1 * sg, z1)]
                uv = [(p[1], -run if i < 2 else -run - long) for i, p in enumerate(pts)]
                n = 3 if d1 < 1e-6 else 4
                put(roof, [(a, b, c + THICK) for a, b, c in pts[:n]], uv[:n], collide)
        run += step
    for side in (0, 1):                                      # gable walls, below any hipped part
        if w.ends[side] in ("hip", "inside") or gable is None:
            continue
        outline = [p for p in prof if _inset(w, side, p[0]) < 1e-6]
        a, b = (w.at(w.length, w.half), w.at(w.length, -w.half)) if side else (w.at(0, -w.half), w.at(0, w.half))
        f = Frame(sink, a, b, z)
        k = f.length / 2 / w.half
        right = [(f.length / 2 + d * k, h) for d, h in outline]
        left = [(f.length / 2 - d * k, h) for d, h in reversed(outline) if d > 1e-6]
        gable(side, f, [*right, *left])
    if not detail:
        return
    d0, z0 = skin[0]
    for sg in (1, -1):                                       # eaves: fascia board and soffit
        e = [(lo(d0), d0 * sg), (hi(d0), d0 * sg)]
        if sg < 0:
            e.reverse()
        uv = [(e[0][0], 0), (e[1][0], 0), (e[1][0], -THICK), (e[0][0], -THICK)]
        put(trim, [(*e[0], z0), (*e[1], z0), (*e[1], z0 + THICK), (*e[0], z0 + THICK)], uv)
        if over:
            i = [(s, w.half * sg) for s, _ in e]
            put(trim, [(*i[0], 0.0), (*i[1], 0.0), (*e[1], z0), (*e[0], z0)], [(0, 0), (w.length, 0), (w.length, over), (0, over)])
    for side, sg in ((1, 1), (0, -1)):
        if w.ends[side] == "inside" or w.party[side]:
            continue
        edge, wall = (hi, w.length) if side else (lo, 0.0)
        if w.ends[side] == "hip":
            if over:
                s = edge(d0)
                e, i = [(s, d0 * sg), (s, -d0 * sg)], [(wall, w.half * sg), (wall, -w.half * sg)]
                uv = [(0, 0), (2 * d0, 0), (2 * d0, -THICK), (0, -THICK)]
                put(trim, [(*e[0], z0), (*e[1], z0), (*e[1], z0 + THICK), (*e[0], z0 + THICK)], uv)
                put(trim, [(*i[0], 0.0), (*i[1], 0.0), (*e[1], z0), (*e[0], z0)], [(0, 0), (d0, 0), (d0, over), (0, over)])
            continue
        for (da, za), (db, zb) in zip(skin[:-1], skin[1:]):  # barge boards and the underside of the verge
            sa, sb = edge(da), edge(db)
            for half in (1, -1):
                p = [(sa, da * half, za), (sb, db * half, zb)]
                if half != sg:
                    p.reverse()
                put(trim, [p[0], p[1], (*p[1][:2], p[1][2] + THICK), (*p[0][:2], p[0][2] + THICK)],
                    [(p[0][1], 0), (p[1][1], 0), (p[1][1], -THICK), (p[0][1], -THICK)])
                if abs(sa - wall) > 0.01 and abs(sa - sb) < 1e-6:
                    q = [(wall, p[1][1], p[1][2]), (wall, p[0][1], p[0][2])]
                    put(trim, [p[1], p[0], q[1], q[0]], [(0, 0), (1, 0), (1, rake), (0, rake)])


def dormer(sink: Sink, w: Wing, s: float, side: int, z: float, wall: str, roof: str, trim: str, window, width=1.5, height=1.45):
    """A gabled dormer standing on the slope; `window(frame, width, height)` fills its front."""
    slope = w.rise / w.half
    front = w.half * 0.74
    foot = (w.half - front) * slope
    back = max(0.05, front - (height + width * 0.45) / slope)
    if foot + height > w.rise * 0.98:
        return
    h = width / 2
    a, b = (w.at(s - h, front * side), w.at(s + h, front * side)) if side > 0 else (w.at(s + h, front * side), w.at(s - h, front * side))
    f = Frame(sink, a, b, z + foot)
    deep = front - back
    f.box(wall, 0, -0.1, -deep, f.length, height, 0, "lr")
    window(f, f.length, height)
    p = lambda s, d: np.array(f.at(s, 0, d)[:2])
    small = Wing(p(0, -deep), p(0, 0), p(f.length, -deep), p(f.length, 0), ("inside", "gable"), width * 0.36)
    wing(sink, small, z + foot + height, roof, trim, over=0.14, rake=0.16,
         gable=lambda _, g, outline: g.wall(wall, outline))


# ---------------------------------------------------------------- sheets over any outline

@dataclasses.dataclass
class Sheet:
    """Gable (or single slope) whose height depends only on the distance from a line."""
    origin: np.ndarray
    across: np.ndarray                                       # unit vector perpendicular to the ridge
    half: float
    rise: float
    single: bool

    def height(self, xy):
        t = (np.asarray(xy, float) - self.origin) @ self.across / self.half
        return self.rise * ((t + 1) / 2 if self.single else 1 - np.abs(t))

    def top(self, a, b):
        """Points (fraction along a-b, height) where the roof meets a wall."""
        out = [(0.0, float(self.height(a)))]
        ta, tb = ((np.asarray(p) - self.origin) @ self.across for p in (a, b))
        if not self.single and ta * tb < 0 and min(abs(ta), abs(tb)) > 0.05:
            out.append((ta / (ta - tb), self.rise))
        return [*out, (1.0, float(self.height(b)))]


def sheet(ring: np.ndarray, pitch, max_rise, single=False, ridge=None) -> Sheet:
    c = np.asarray(Polygon(ring).minimum_rotated_rectangle.exterior.coords)[:4]
    e = [c[1] - c[0], c[2] - c[1]]
    k = 0 if np.hypot(*e[0]) >= np.hypot(*e[1]) else 1
    if ridge is not None:
        k = int(np.argmax([abs(v @ ridge) / np.hypot(*v) for v in e]))
    across = e[1 - k] / np.hypot(*e[1 - k])
    half = np.hypot(*e[1 - k]) / 2
    rise = min(half * pitch, max_rise)
    return Sheet(c.mean(0), across, half, rise * (0.7 if single else 1), single)


def cover(sink: Sink, sh: Sheet, ring: np.ndarray, z: float, roof: str, trim: str, over=0.3, detail=True, collide=None):
    """Roof skin, fascia and soffit of a sheet."""
    outer = offset(ring, over) if over else ring
    poly = Polygon(outer)
    if not poly.is_valid:
        outer, poly = ring, Polygon(ring)
    parts = [poly]
    if not sh.single:
        along = np.array((-sh.across[1], sh.across[0])) * 1e3
        parts = split(poly, LineString((sh.origin - along, sh.origin + along))).geoms
    slope = math.hypot(sh.half, sh.rise * (0.5 if sh.single else 1)) / sh.half
    for part in parts:
        flat_face(sink, roof, part, lambda xy: z + THICK + sh.height(xy), collide)
        mat, c, pos, _, tris = sink.meshes[-1]
        rel = pos[:, :2] - sh.origin
        d = rel @ sh.across
        sink.meshes[-1] = (mat, c, pos, np.column_stack((rel @ (-sh.across[1], sh.across[0]) * np.where(d.mean() > 0, -1, 1),
                                                         np.abs(d) * slope)), tris)
    if not detail:
        return
    for i in range(len(outer)):
        a, b = outer[i], outer[(i + 1) % len(outer)]
        ln = float(np.hypot(*(b - a)))
        if ln < 0.02:
            continue
        top = [((a + (b - a) * t), h) for t, h in sh.top(a, b)]
        for (p, hp), (q, hq) in zip(top[:-1], top[1:]):
            sink.face(trim, [(*p, z + hp), (*q, z + hq), (*q, z + hq + THICK), (*p, z + hp + THICK)],
                      [(0, 0), (ln, 0), (ln, -THICK), (0, -THICK)])
    if over:
        body = Polygon(ring).buffer(-0.02)
        for part in parts:
            flat_face(sink, trim, part.difference(body), lambda xy: z + sh.height(xy), up=False)


def attic_opening(outline, width=0.9, height=1.1, round_top=False):
    """An (outline, box) for a small window centred in a gable, or None when the gable is too low."""
    top = max(p[1] for p in outline)
    mid = (min(p[0] for p in outline) + max(p[0] for p in outline)) / 2
    span = max(p[0] for p in outline) - min(p[0] for p in outline)
    if top < height + 1.1 or span < 3.2:
        return None
    z = top * 0.22
    b = (mid - width / 2, z, mid + width / 2, z + height)
    return arch(*b, width / 2 if round_top else 0), b
