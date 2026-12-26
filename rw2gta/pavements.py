"""Which sides of a street have no pavement, seen in the aerial photo that also gives the roof colours.

The map data names pavements for few streets. Without a word a street with houses used to get one on both sides, which is wrong
for many suburbs and changes from one block to the next. A pavement behind a strip of lawn shows in the photo as a pale line
with green on both sides. Every side of every block is looked at by itself. Trees and shadows hide much, so there are three
answers, and only a clear "no" takes a pavement away.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

REACH = np.arange(-1.0, 9.6, 0.5)                            # metres beyond the kerb
FLANK = 4                                                    # steps of that to the lawn on both sides of the pale line
LAWN = 5.0                                                   # how much greener than grey
LIT = 95.0                                                   # darker is shade or the crown of a tree
SEEN = 20                                                    # metres of open lawn that are enough for an answer


def measure(green, light) -> tuple[float, int, bool]:
    """(share of the length with a pale line, metres of open lawn, whether green begins at the kerb) of one side of a block,
    from [metre along the street, step of REACH]."""
    lawn = (green > LAWN) & (light > LIT)
    share, seen = 0.0, 0
    for i in range(FLANK, len(REACH) - FLANK):
        ok = lawn[:, i - FLANK] & lawn[:, i + FLANK]
        n = int(ok.sum())
        seen = max(seen, n)
        if n < 12:
            continue
        pale = light[:, i] - (light[:, i - FLANK] + light[:, i + FLANK]) / 2 > 12
        grey = (green[:, i - FLANK] + green[:, i + FLANK]) / 2 - green[:, i] > 2
        share = max(share, float((ok & pale & grey).sum()) / n)
    # a pavement right at the kerb has no lawn before it: only where green begins at the kerb there is surely none
    far = lawn[:, REACH >= 3.0].sum(1) >= 4
    near = lawn[:, (REACH >= 0.5) & (REACH <= 1.5)].any(1)
    return share, seen, bool(far.sum() >= SEEN and near[far].mean() > 0.45)


def bare(one, other) -> tuple[bool, bool]:
    """Which of the two sides of a block have no pavement, from what was measured on each. None is a side that was not seen."""
    clear = [q is not None and q[1] >= SEEN and q[0] < 0.1 for q in (one, other)]
    if all(clear) and (one[2] or other[2]):                  # nothing on either side
        return True, True
    # beside a pavement on the other side it takes more: most streets have two
    return tuple(c and q[2] and q[0] < 0.04 and (o is not None and o[0] >= 0.25) for c, q, o in zip(clear, (one, other), (other, one)))


def blocks(w, classes):
    """(road, from, to) between crossings of streets, in metres along the road."""
    uses: dict[str, int] = {}
    for r in w.roads:
        if r.cls in classes:
            for key, f in r.connectors:
                uses[key] = uses.get(key, 0) + (1 if f < 1e-6 or f > 1 - 1e-6 else 2)
    for r in w.roads:
        if r.cls not in classes or r.bridge or r.tunnel or len(r.line) < 2:
            continue
        long = LineString(r.line).length
        cuts = sorted({0.0, long, *(f * long for key, f in r.connectors if uses[key] > 2)})
        yield from ((r, a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 1)


def _sample(w, img, x, y):
    high, wide = img.shape[:2]
    i = np.clip((x + w.half_w) / (2 * w.half_w) * wide - 0.5, 0, wide - 1.001)
    j = np.clip((w.half_h - y) / (2 * w.half_h) * high - 0.5, 0, high - 1.001)
    a, b = i.astype(int), j.astype(int)
    u, v = (i - a)[..., None], (j - b)[..., None]
    at = lambda q, p: img[q, p].astype(np.float32)
    rgb = (at(b, a) * (1 - u) + at(b, a + 1) * u) * (1 - v) + (at(b + 1, a) * (1 - u) + at(b + 1, a + 1) * u) * v
    return rgb[..., 1] - (rgb[..., 0] + rgb[..., 2]) / 2, rgb.mean(-1)


def look(w, img, classes):
    """[(road, from, to, {side: measurement}, {side: no pavement there})] for every block, side 1 is left and -1 right."""
    out = []
    for r, a, b in blocks(w, classes):
        s = np.arange(a + 9.0, b - 9.0)
        if len(s) < SEEN:
            continue
        line = LineString(r.line)
        p, q = (shapely.get_coordinates(shapely.line_interpolate_point(line, s + d)) for d in (0.0, 0.5))
        t = q - p
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        got = {}
        for side in (1, -1):
            x, y = (p[:, k, None] + n[:, None] * side * (r.width / 2 + REACH) for k, n in ((0, -t[:, 1]), (1, t[:, 0])))
            ok = (np.abs(x) < w.half_w - 1).all(1) & (np.abs(y) < w.half_h - 1).all(1)
            if ok.sum() >= SEEN:
                got[side] = measure(*_sample(w, img, x[ok], y[ok]))
        out.append((r, a, b, got, dict(zip((1, -1), bare(got.get(1), got.get(-1))))))
    return out


def fill(w, img, classes) -> int:
    """Set `w.bare`, strips beside the streets that surely have no pavement. Returns how many there are."""
    from .roads import _walk_tag, strip
    w.bare = []
    if img is not None:
        w.bare = [strip(r.line, a, b, side * (r.width / 2 + 1.2), 1.6) for r, a, b, _, none in look(w, img, classes)
                  for side in (1, -1) if none[side] and _walk_tag(r.tags, side) is None]
    return len(w.bare)
