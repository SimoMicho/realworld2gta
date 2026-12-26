"""Thin see-through layers over the ground that hide its straight borders: grass that creeps over the edge of a path,
dirt in the gutter, tar patches, cracks, oil and manholes on the streets.

Names start with "d_". They are drawn with the game's `decal.sps`, right after the surface they lie on.
"""
from __future__ import annotations

import zlib

import numpy as np
import shapely
from PIL import Image, ImageDraw

from .textures import band, rng_for
from . import climate
from .traffic import cover

LIFT = 0.012
FRINGE, GUTTER = 0.34, 0.75          # how far they reach over the hard side, in metres
FRINGE_LONG, GUTTER_LONG = 2.4, 4.0  # metres per repeat
COURSE, SEAM, DUST, FOOT = 0.26, 0.34, 1.1, 0.5     # whole width of what lies on the border of two materials; reach of dirt at a wall
HARD = ("road", "lot", "parking", "sidewalk", "paving", "cobble", "concrete", "drive", "court_blue", "court_green", "track_grey")
STONES = ("cobble", "paving")
LOOSE = ("gravel", "dirt", "sand", "bark", "desert")


# ---------------------------------------------------------------- pictures (RGBA)

def _fringe(r):
    """Grass blades that grow from the top edge down over the pavement."""
    w, h, k = 512, 128, 2
    img = Image.new("RGBA", (w * k, h * k), (66, 76, 42, 0))
    d = ImageDraw.Draw(img)
    base = np.array((80, 92, 50))
    for n, reach in ((900, 0.42), (520, 0.72), (150, 1.0)):
        for x, a, ln, tone, dry in zip(r.uniform(0, w, n), r.normal(0, 0.5, n), r.uniform(0.35, 1, n) * reach, r.normal(0.95, 0.16, n), r.random(n) < 0.08):
            c = tuple(int(v) for v in np.clip((np.array((122, 116, 72)) if dry else base) * tone, 0, 255)) + (255,)
            for shift in (-w, 0, w):
                p, q = (x + shift) * k, (x + shift + np.sin(a) * h * ln * 0.7) * k
                d.polygon([(p - 3 * k, 0), (p + 3 * k, 0), (q, h * ln * 0.94 * k)], fill=c)
    return np.asarray(img.resize((w, h), Image.LANCZOS)).copy()


def _gutter(r):
    """Dust and dark dirt that fades out from the kerb."""
    h, w = 64, 512
    fade = np.linspace(1, 0, h)[:, None] ** 1.5
    dirt = np.clip(0.62 + 0.24 * _strip(r, h, w, 14) + 0.12 * _strip(r, h, w, 3), 0, 1) * fade
    rgb = np.array((52, 47, 40)) + 8 * _strip(r, h, w, 5)[..., None]
    out = np.dstack((rgb, dirt * 190))
    leaf = (r.random((h, w)) < 0.006 * fade)
    out[leaf] = (104, 82, 48, 235)
    out[-1] = out[-1] * (1, 1, 1, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _strip(r, h, w, size):
    """Seamless soft noise around 0."""
    n = r.standard_normal((h, w))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    out = np.fft.ifft2(np.fft.fft2(n) * np.exp(-((fx ** 2 + fy ** 2) * size ** 2 * 6))).real
    return out / out.std()


def _stains(r):
    """2 x 2 cells: tar patch, cracks, oil, manhole."""
    s = 256
    y, x = np.mgrid[0:s, 0:s] / s - 0.5
    noise = lambda size: _strip(r, s, s, size)
    cells = []
    edge = np.maximum(np.abs(x) / 0.44, np.abs(y) / 0.40) + 0.02 * noise(8)
    seal = np.clip(1 - np.abs(edge - 0.96) / 0.035, 0, 1)
    a = np.clip((1 - edge) * 40, 0, 1)
    cells.append(np.dstack((np.full((s, s, 3), 50.0) + 5 * noise(1.2)[..., None] - 22 * seal[..., None], a * (150 + 80 * seal))))
    img = Image.new("L", (s * 2, s * 2))
    d = ImageDraw.Draw(img)
    for _ in range(5):
        p, a = r.uniform(0.3, 0.7, 2) * s * 2, r.uniform(0, 6.28)
        for _ in range(60):
            q = p + np.array((np.cos(a), np.sin(a))) * 9
            if not (14 < q[0] < s * 2 - 14 and 14 < q[1] < s * 2 - 14):
                break
            d.line((*p, *q), fill=255, width=int(r.integers(2, 5)))
            p, a = q, a + r.normal(0, 0.42)
    crack = np.asarray(img.resize((s, s), Image.LANCZOS), float)
    cells.append(np.dstack((np.full((s, s, 3), 30.0), crack * 0.9)))
    blot = np.exp(-((x * 1.0) ** 2 + (y * 1.6) ** 2) * 26) * (1 + 0.5 * noise(9))
    for _ in range(26):
        u, v = r.normal(0, 0.16, 2)
        blot = np.maximum(blot, np.clip(1.4 - np.hypot(x - u, y - v) / r.uniform(0.006, 0.03), 0, 1) * 0.9)
    blot *= np.clip((0.48 - np.hypot(x, y)) * 12, 0, 1)
    cells.append(np.dstack((np.full((s, s, 3), 26.0) + (4, 2, 0), np.clip(blot, 0, 1) * 170)))
    rr = np.hypot(x, y)
    grid = ((np.floor((x + 0.5) * 22) + np.floor((y + 0.5) * 22)) % 2) * 16
    iron = 74 + grid + 5 * noise(1.2) - 34 * (np.abs(rr - 0.40) < 0.014) - 30 * (np.abs(rr - 0.46) < 0.012)
    cells.append(np.dstack((np.repeat(iron[..., None], 3, 2) * (1.02, 0.98, 0.93), np.clip((0.475 - rr) * 80, 0, 1) * 255)))
    c = [np.clip(q, 0, 255).astype(np.uint8) for q in cells]
    return np.vstack((np.hstack(c[:2]), np.hstack(c[2:])))


def _course(r):
    """One row of worn setts, as laid along the edge of a stone street, in a line of dirt."""
    w, h, n = 512, 64, 14
    out = np.zeros((h, w, 4))
    y, x = np.mgrid[0:h, 0:w]
    out[..., :3] = (58, 53, 46)
    out[..., 3] = 150 * np.clip(1.25 - np.abs(y / (h - 1) - 0.5) * 2.5 + 0.2 * _strip(r, h, w, 3), 0, 1)
    ends = np.arange(n + 1) * w / n + np.concatenate(([0], r.uniform(-3, 3, n - 1), [0]))
    grain = _strip(r, h, w, 1.2)
    for a, b in zip(ends, ends[1:]):
        tone = np.array((128, 122, 113)) * r.uniform(0.82, 1.12)
        edge = np.minimum(np.minimum(x - a, b - 1 - x) - 1.5, np.minimum(y - 9, h - 10 - y) + r.uniform(-1.5, 1.5))
        k = np.clip(edge / 2.0, 0, 1)[..., None]
        out[..., :3] = out[..., :3] * (1 - k) + k * (tone * np.clip(0.72 + edge / 22, 0.72, 1)[..., None] + 7 * grain[..., None])
        out[..., 3] = np.maximum(out[..., 3], k[..., 0] * 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def _seam(r):
    """A narrow joint with a little dirt, fading out to both sides. It must stay straight: a wavy line looks like a crack."""
    h, w = 64, 512
    y = np.abs(np.linspace(-1, 1, h))[:, None]
    line = np.clip(1 - np.abs(np.linspace(-1, 1, h)[:, None] - 0.02 * _strip(r, 1, w, 9)) / 0.10, 0, 1)
    soft = np.clip(1 - y, 0, 1) ** 1.3 * np.clip(0.5 + 0.3 * _strip(r, h, w, 6), 0, 1)
    return np.dstack((np.full((h, w, 3), (50.0, 46, 40)) + 6 * _strip(r, h, w, 2)[..., None], np.clip(line * 85 + soft * 70, 0, 150))).clip(0, 255).astype(np.uint8)


def _dust(r):
    """Loose grains that strayed over the edge, denser at the middle."""
    h, w = 128, 512
    y = np.abs(np.linspace(-1, 1, h))[:, None]
    fade = np.clip(1 - y, 0, 1)
    cloud = np.clip(fade ** 1.2 * (0.75 + 0.35 * _strip(r, h, w, 10)), 0, 1)
    grain = (r.random((h, w)) < 0.5 * fade ** 1.5)
    rgb = np.array((136, 122, 98)) + 16 * _strip(r, h, w, 1.0)[..., None]
    return np.dstack((rgb, np.clip(cloud * 150 + grain * 95 * fade, 0, 240))).clip(0, 255).astype(np.uint8)


def _foot(r):
    """Splashed dirt along the foot of a wall."""
    h, w = 64, 512
    fade = np.linspace(1, 0, h)[:, None] ** 1.8
    a = np.clip(0.7 + 0.3 * _strip(r, h, w, 12) + 0.1 * _strip(r, h, w, 2), 0, 1) * fade
    return np.dstack((np.full((h, w, 3), (44.0, 40, 35)) + 5 * _strip(r, h, w, 4)[..., None], a * 170)).clip(0, 255).astype(np.uint8)


PICTURES = {"d_fringe": _fringe, "d_gutter": _gutter, "d_stains": _stains, "d_course": _course, "d_seam": _seam, "d_dust": _dust, "d_foot": _foot}


def texture(name: str) -> np.ndarray:
    return PICTURES[name](rng_for(name))


# ---------------------------------------------------------------- strips

def _borders(area, step):
    """Pieces of the outline as (start, end) with the area on their left."""
    a, b = [], []
    for ring in shapely.get_parts(shapely.get_rings(shapely.get_parts(shapely.orient_polygons(area)))):
        c = shapely.get_coordinates(shapely.segmentize(ring, step))
        a.append(c[:-1])
        b.append(c[1:])
    return (np.concatenate(a), np.concatenate(b)) if a else (np.zeros((0, 2)),) * 2


def _strips(w, mat, a, b, side, wide, repeat, keep, put, rng):
    """Quads along a-b reaching `wide` metres to `side` (+1 left, -1 right), where `keep(mid)` holds."""
    d = b - a
    ln = np.hypot(*d.T)
    ok = ln > 0.08
    a, b, d, ln = a[ok], b[ok], d[ok], ln[ok]
    n = np.column_stack((-d[:, 1], d[:, 0])) / ln[:, None] * side
    ok = keep((a + b) / 2, n)
    a, b, ln, n = a[ok], b[ok], ln[ok], n[ok]
    if not len(a):
        return
    corner = [a - n * 0.03, b - n * 0.03, b + n * wide, a + n * wide]
    inside = [a + n * 0.06, b + n * 0.06, b + n * wide, a + n * wide]          # heights are those of the hard side
    z = np.stack([w.surface(*q.T) for q in inside], 1)
    ok = np.ptp(z, axis=1) < 0.1 + 0.15 * ln                                    # a step lies in between
    start = rng.random(len(a))
    u0, u1 = start, start + np.maximum(np.round(ln / repeat * 8), 1) / 8
    uv = np.stack([np.column_stack(q) for q in ((u0, 0 * u0), (u1, 0 * u0), (u1, 0 * u0 + 1), (u0, 0 * u0 + 1))], 1)
    pos = np.dstack((np.stack(corner, 1), z + LIFT))
    if side < 0:
        pos, uv = pos[:, ::-1], uv[:, ::-1]
    put(mat, pos[ok], uv[ok])


def _rows(w, mat, a, b, wide, repeat, put, rng):
    """A band of `wide` metres along the middle of a border, its quads mitred so that no gap opens at a bend."""
    d = b - a
    ln = np.hypot(*d.T)
    ok = ln > 0.05
    a, b, d, ln = a[ok], b[ok], d[ok], ln[ok]
    if not len(a):
        return
    n = np.column_stack((-d[:, 1], d[:, 0])) / ln[:, None]
    key = lambda p: [tuple(q) for q in np.round(p, 2)]
    ends: dict[tuple, list] = {}
    for i, (p, q) in enumerate(zip(key(a), key(b))):
        ends.setdefault(p, []).append(i)
        ends.setdefault(q, []).append(i)

    def mitre(p):
        out = n * 1.0
        for i, k in enumerate(key(p)):
            mate = ends[k]
            if len(mate) == 2:
                m = n[mate[0]] + n[mate[1]]
                size = np.hypot(*m)
                if size > 1.2:                                   # a sharper corner keeps its square ends
                    out[i] = m / size / (size / 2)
        return out * wide / 2
    na, nb = mitre(a), mitre(b)
    corner = np.stack((a - na, b - nb, b + nb, a + na), 1)
    z = w.surface(*corner.reshape(-1, 2).T).reshape(-1, 4)
    ok = np.ptp(z, axis=1) < 0.05 + 0.2 * ln                     # both sides lie flush
    start = rng.random(len(a))
    u0, u1 = start, start + ln / repeat
    uv = np.stack([np.column_stack(q) for q in ((u0, 0 * u0 + 1), (u1, 0 * u0 + 1), (u1, 0 * u0), (u0, 0 * u0))], 1)
    if ok.any():
        put(mat, np.dstack((corner, z + LIFT * 1.3))[ok], uv[ok])


def _tracks(w):
    track = getattr(w.strata, "rail", None)
    return track.near if track else None


def _borders_between(w, put, rng):
    """Something to look at where two flat materials meet: setts beside stone, dust beside loose ground, else a dirty joint."""
    shape = {m: g for m, g in w.ground.items() if m in HARD + LOOSE and not g.is_empty}
    have = [m for m in HARD + LOOSE if m in shape]
    track = _tracks(w)
    for m in [*(shape[m] for m in have), *([track] if track is not None else [])]:
        shapely.prepare(m)
    rank = {m: 0 if m in STONES else 1 if m in LOOSE else 2 for m in have}
    order = sorted(have, key=lambda m: (rank[m], HARD.index(m) if m in HARD else 0))
    for i, m in enumerate(order):
        rest = order[i + 1:]
        if not rest or m in ("parking",):
            continue
        a, b = _borders(shape[m], 2.5)
        if not len(a):
            continue
        d = b - a
        n = np.column_stack((d[:, 1], -d[:, 0])) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]       # away from the material
        out = (a + b) / 2 + n * 0.1
        other = np.full(len(a), "", object)
        for q in rest:
            if {m, q} <= {"road", "lot", "parking"}:
                continue
            free = other == ""
            other[free & shapely.contains_xy(shape[q], out[:, 0], out[:, 1])] = q
        if track is not None:                                    # rails stay clean
            other[shapely.contains_xy(track, *((a + b) / 2).T)] = ""
        loose = np.isin(other, LOOSE) | (m in LOOSE) & (other != "")
        stone = (other != "") & ~loose & ((m == "cobble") | (m == "paving") & np.isin(other, ("road", "lot", "parking", "concrete", "drive")))
        seam = (other != "") & ~loose & ~stone
        for mat, k, wide, repeat in (("d_dust", loose, DUST, 3.0), ("d_course", stone, COURSE, 3.0), ("d_seam", seam, SEAM, 4.0)):
            if k.any():
                _rows(w, mat, a[k], b[k], wide, repeat, put, rng)


def _stain_quads(w, put, rng):
    """Patches, cracks, oil and manholes along the streets."""
    pos, uv = [], []
    road, track = cover(w, "road"), _tracks(w)
    if track is not None:
        road = road.difference(track)
    shapely.prepare(road)
    for r in w.roads:
        if not r.drivable or r.bridge or r.tunnel or r.surface in ("gravel", "dirt", "unpaved") or r.cls == "service":
            continue
        line = shapely.LineString(r.line)
        for s in np.arange(rng.uniform(4, 14), line.length - 4, 13.0):
            s += rng.uniform(-4, 4)
            p, q = shapely.get_coordinates(shapely.line_interpolate_point(line, (max(s - 0.5, 0), s + 0.5)))
            u = (q - p) / max(np.hypot(*(q - p)), 1e-6)
            v = np.array((-u[1], u[0]))
            kind = rng.choice(4, p=(0.24, 0.38, 0.26, 0.12))
            half = (rng.uniform(0.7, 1.9), rng.uniform(1.0, 1.9), rng.uniform(0.5, 0.95), 0.36)[kind]
            along = half * (rng.uniform(1.0, 2.6) if kind == 0 else 1.0)
            lane = r.width / 4 if not r.oneway else 0.0
            mid = p + v * (lane * rng.choice((-1, 1)) + rng.normal(0, 0.4) + (0.8 if kind == 3 else 0.0))
            if kind in (1, 2):
                t = rng.uniform(0, 6.28)
                u, v = u * np.cos(t) + v * np.sin(t), v * np.cos(t) - u * np.sin(t)
            c = np.array([mid - u * along - v * half, mid + u * along - v * half, mid + u * along + v * half, mid - u * along + v * half])
            if shapely.contains_xy(road, c[:, 0], c[:, 1]).all():
                pos.append(np.column_stack((c, w.surface(*c.T) + LIFT)))
                x, y, e = (kind % 2) / 2, (kind // 2) / 2, 0.004
                uv.append([(x + e, y + 0.5 - e), (x + 0.5 - e, y + 0.5 - e), (x + 0.5 - e, y + e), (x + e, y + e)])
    if pos:
        put("d_stains", np.array(pos), np.array(uv))


def build(w, tiles, meshes) -> None:
    """Add the layers to the ground meshes."""
    rng, tree = np.random.default_rng(zlib.crc32((f"{w.lat0:.5f},{w.lon0:.5f} decals" + ("" if w.core is w.extent else f" {w.x0:.0f} {w.y0:.0f}")).encode())), shapely.STRtree(tiles)

    def put(mat, pos, uv):
        i, t = tree.query(shapely.points(pos[..., :2].mean(1)), predicate="intersects")
        _, first = np.unique(i, return_index=True)
        i, t = i[first], t[first]
        for k in np.unique(t):
            m = i[t == k]
            base = np.arange(len(m))[:, None] * 4
            up = np.tile((0.0, 0, 1), (len(m) * 4, 1))
            meshes[k].add(mat, pos[m].reshape(-1, 3), uv[m].reshape(-1, 2), np.concatenate((base + (0, 1, 2), base + (0, 2, 3))), normals=up, collide=None)

    hard, road = cover(w, "sidewalk", "drive", "concrete", "paving", "gravel", "lot", "bark"), cover(w, "road")
    lawn = cover(w, "grass", "forest", "meadow") if not climate.of(w).winter else shapely.Polygon()       # no green fringe on snow
    for g in (hard, road):
        shapely.prepare(g)

    def beside(mid, n):
        q = mid + n * 0.15
        return shapely.contains_xy(hard, q[:, 0], q[:, 1])

    def kerb(mid, n):
        q, o = mid + n * 0.3, mid - n * 0.12
        return shapely.contains_xy(road, q[:, 0], q[:, 1]) & (w.surface(*o.T) - w.surface(*q.T) > 0.07)

    if not lawn.is_empty:
        _strips(w, "d_fringe", *_borders(lawn, 3.0), -1, FRINGE, FRINGE_LONG, beside, put, rng)
    _borders_between(w, put, rng)
    walls = [b.poly for b in w.buildings if b.min_height < 2 and getattr(b, "special", "") != "canopy"]
    if walls:                                                # dirt where walls stand on hard ground
        ground = cover(w, *HARD)
        shapely.prepare(ground)

        def open_ground(mid, n):
            q = mid + n * 0.2
            return shapely.contains_xy(ground, q[:, 0], q[:, 1])
        _strips(w, "d_foot", *_borders(shapely.union_all(walls), 4.0), -1, FOOT, GUTTER_LONG, open_ground, put, rng)
    if not road.is_empty:
        _strips(w, "d_gutter", *_borders(road, 5.0), 1, GUTTER, GUTTER_LONG, kerb, put, rng)
        _stain_quads(w, put, rng)
