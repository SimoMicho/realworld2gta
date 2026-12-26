"""Procedural tileable textures and BC1 encoding. No game or third-party images are used."""
from __future__ import annotations

import zlib

import numpy as np
from PIL import Image, ImageDraw

SIZE = 256


def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()))


def noise(rng, size=SIZE, octaves=(4, 8, 16, 32, 64, 128), gain=0.6) -> np.ndarray:
    """Tileable value noise in [0, 1]."""
    out, amp, tot = np.zeros((size, size)), 1.0, 0.0
    for o in octaves:
        g = rng.random((o, o))
        t = np.arange(size) * o / size
        i = t.astype(int)
        f = t - i
        f = f * f * (3 - 2 * f)
        a, b = g[i % o], g[(i + 1) % o]
        r = a * (1 - f[:, None]) + b * f[:, None]
        out += amp * (r[:, i % o] * (1 - f) + r[:, (i + 1) % o] * f)
        tot += amp
        amp *= gain
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-9)


def tint(base, var, amount) -> np.ndarray:
    """RGB float image from a base colour modulated by a [0,1] map."""
    return np.clip(np.asarray(base, float)[None, None] * (1 + amount * (var[..., None] - 0.5) * 2), 0, 255)


# ---------------------------------------------------------------- ground

def band(rng, size, lo, hi) -> np.ndarray:
    """Tileable noise with details between lo and hi cycles per tile, zero mean, unit deviation.

    Nothing slower than `lo` is left in, so repeats of the tile do not show up as blotches.
    """
    f = np.fft.fft2(rng.standard_normal((size, size)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(size, 1 / size), np.fft.fftfreq(size, 1 / size)))
    out = np.fft.ifft2(f * (1 / (1 + (lo / np.maximum(k, 1e-6)) ** 6)) / (1 + (k / hi) ** 4)).real
    return out / out.std()


def _paint(base, *layers) -> np.ndarray:
    """RGB image: base colour times (1 + sum of amount * map)."""
    v = 1 + sum(amount * m for m, amount in layers)
    return np.asarray(base, float)[None, None] * v[..., None]


def _mix(img, colour, mask):
    return img * (1 - mask[..., None]) + np.asarray(colour, float) * mask[..., None]


def _cracks(rng, size, count, length) -> np.ndarray:
    """Thin wandering lines in [0, 1], wrapping around the tile."""
    out = np.zeros((size, size))
    for _ in range(count):
        n = int(length * rng.uniform(0.5, 1.2))
        a = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.16, n))
        x, y = (rng.uniform(0, size) + np.cumsum(f(a)) for f in (np.cos, np.sin))
        x, y = np.floor(x).astype(int), np.floor(y).astype(int)
        for dx, dy, v in ((0, 0, 1.0), (1, 0, 0.45), (0, 1, 0.45)):
            i = (y + dy) % size, (x + dx) % size
            out[i] = np.maximum(out[i], v)
    return out


def _asphalt(rng, size, base=(74, 74, 76), cracks=5) -> np.ndarray:
    fine = band(rng, size, size / 9, size / 2)
    img = _paint(base, (fine, 0.085), (band(rng, size, 14, 40), 0.018))
    img = _mix(img, (128, 126, 122), np.clip(band(rng, size, size / 7, size / 2) - 2.1, 0, 1) * 0.6)  # light aggregate
    return _mix(img, (44, 44, 46), _cracks(rng, size, cracks, size * 0.45) * 0.45)


def _cells(size, nx, ny, bond=0.0, gap=2):
    """(cell id, joint mask) of a grid of slabs; odd rows are shifted by `bond` of a slab."""
    y, x = np.mgrid[0:size, 0:size]
    row = y * ny // size
    fx = (x * nx / size + bond * (row % 2)) % nx
    joint = np.minimum(fx % 1, 1 - fx % 1) * size / nx < gap / 2
    fy = y * ny / size % 1
    return row * nx + fx.astype(int), joint | (np.minimum(fy, 1 - fy) * size / ny < gap / 2)


def _slabs(rng, size, base, nx, ny, bond, gap, spread, grain, dark=0.62):
    ids, joint = _cells(size, nx, ny, bond, gap)
    img = _paint(base, (rng.normal(0, 1, nx * ny)[ids], spread), (band(rng, size, size / 12, size / 2), grain))
    return _mix(img, np.asarray(base, float) * dark, joint * 0.85)


def _road(r):
    return _asphalt(r, 512)


def _lot(r):
    return _asphalt(r, 512, (76, 76, 77), 9)


def _bays(r):
    """One parking module, 16.6 m square: an aisle through the middle with six bays on both sides."""
    size, px = 512, 512 / 16.6
    img = _asphalt(r, size, (76, 76, 77), 6)
    y, x = np.mgrid[0:size, 0:size]
    bay = size / 6
    side = np.abs(y - size / 2) > 3.0 * px
    line = side & (np.abs((x + bay / 2) % bay - bay / 2) < 0.065 * px)
    line |= np.minimum(y, size - 1 - y) < 0.05 * px
    return _mix(img, (206, 205, 198), line * np.clip(0.85 - 0.14 * band(r, size, 30, 200), 0, 1))


def _mark(base):
    def make(r):
        img = _paint(base, (band(r, 256, 20, 128), 0.035))
        return _mix(img, (110, 109, 106), np.clip(band(r, 256, 24, 128) - 1.5, 0, 1) * 0.5)
    return make


def _zebra(r):
    img = _asphalt(r, 256, cracks=0)
    x = np.arange(256)[None, :].repeat(256, 0)
    y = x.T
    return _mix(img, (218, 217, 210), (np.abs(y - 128) < 64) * np.clip(0.92 - 0.12 * band(r, 256, 12, 100), 0, 1))


def _grass(r, base=(80, 92, 50), size=1024):
    """A mown lawn: thousands of short blades over a darker ground, with paler and dry patches."""
    img = Image.new("RGB", (size, size), tuple(int(c * 0.72) for c in base))
    d = ImageDraw.Draw(img)
    n = 60000
    x, y = r.uniform(0, size, n), r.uniform(0, size, n)
    a, ln = r.normal(np.pi / 2, 0.9, n), r.uniform(4, 11, n)
    light, dry = r.normal(1.0, 0.16, n), r.random(n) < 0.07
    dx, dy = np.cos(a) * ln, np.sin(a) * ln
    tone = np.array(base)[None] * light[:, None]
    tone[dry] = np.array((122, 116, 72)) * light[dry, None]
    tone = np.clip(tone, 0, 255).astype(int)
    for k in range(n):
        d.line((x[k], y[k], x[k] + dx[k], y[k] + dy[k]), fill=tuple(tone[k]))
        if x[k] + dx[k] > size or x[k] + dx[k] < 0 or y[k] + dy[k] > size:      # keep the tile seamless
            ox, oy = -size * np.sign(dx[k]) * (not 0 <= x[k] + dx[k] <= size), -size * (y[k] + dy[k] > size)
            d.line((x[k] + ox, y[k] + oy, x[k] + dx[k] + ox, y[k] + dy[k] + oy), fill=tuple(tone[k]))
    img = np.asarray(img, float) * (1 + 0.05 * band(r, size, 60, 400) + 0.05 * band(r, size, 160, 700))[..., None]
    return np.clip(img, 0, 255)


def _forest(r):
    img = _paint((80, 78, 48), (band(r, 512, 50, 250), 0.18), (band(r, 512, 20, 60), 0.07))
    img = _mix(img, (118, 94, 56), np.clip(band(r, 512, 40, 130) - 1.0, 0, 1) * 0.5)        # leaf litter
    return _mix(img, (66, 82, 38), np.clip(band(r, 512, 24, 90) - 0.7, 0, 1) * 0.6)


def _gravel(r, base=(136, 130, 120)):
    stones = band(r, 256, 26, 60)
    img = _paint(base, (stones, 0.13), (band(r, 256, 60, 128), 0.08))
    return _mix(img, (70, 66, 60), np.clip(-stones - 1.1, 0, 1) * 0.7)


def _gravel_of(base):
    return lambda r: _gravel(r, base)


def _soil(base, grain=0.07):
    return lambda r: _paint(base, (band(r, 256, 40, 128), grain), (band(r, 256, 16, 40), grain * 0.45))


def _rock(r):
    a = np.abs(band(r, 512, 9, 40))
    img = _paint((122, 116, 106), (a, -0.10), (band(r, 512, 60, 250), 0.09), (band(r, 512, 16, 60), 0.06))
    return _mix(img, (70, 66, 60), np.clip(0.12 - a, 0, 0.12) * 5)


def _water(r):
    return _paint((92, 134, 140), (band(r, 256, 7, 26), 0.03))        # only for the preview, the game has a shader for water


def _pool(r):
    ids, joint = _cells(256, 16, 16, gap=1.5)
    img = _paint((92, 176, 196), (np.abs(band(r, 256, 5, 14)), -0.07), (r.normal(0, 1, 256)[ids], 0.015))
    return _mix(img, (168, 214, 222), joint * 0.4)


def _planks(r):
    img = _slabs(r, 256, (134, 114, 90), 12, 1, 0.0, 2.5, 0.06, 0.04, 0.4)
    return img * (1 + 0.05 * band(r, 256, 8, 60).mean(1)[:, None, None])


def _snow(r):
    drift = band(r, 512, 5, 18)
    img = _paint((224, 230, 238), (drift, 0.018), (band(r, 512, 40, 200), 0.012))
    return _mix(img, (196, 208, 226), np.clip(-drift - 0.9, 0, 1) * 0.5)


def _meadow(r):
    """Knee-high grass that nobody mows: longer blades, more straw, a few flowers."""
    img = _grass(r, (92, 98, 52), 512)
    img = _mix(img, (126, 118, 72), np.clip(band(r, 512, 14, 50) - 0.8, 0, 1) * 0.4)
    return _mix(img, (76, 88, 44), np.clip(band(r, 512, 12, 44) - 0.8, 0, 1) * 0.5)


def _scrub(r):
    """Dry tufts on open soil."""
    img = _paint((138, 124, 82), (band(r, 512, 50, 250), 0.09), (band(r, 512, 16, 50), 0.05))
    img = _mix(img, (112, 106, 60), np.clip(band(r, 512, 26, 90) - 0.5, 0, 1) * 0.6)
    return _mix(img, (86, 78, 52), np.clip(band(r, 512, 60, 200) - 1.5, 0, 1) * 0.6)


def _field(r):
    """Ploughed land with young crops, 12 rows to the tile."""
    y = np.arange(512)[:, None] * 12 / 512 * 2 * np.pi
    wave = np.sin(y + 0.5 * band(r, 512, 6, 20))
    img = _paint((118, 98, 70), (wave, 0.13), (band(r, 512, 40, 240), 0.09))
    return _mix(img, (88, 104, 48), np.clip(wave - 0.45 + 0.35 * band(r, 512, 24, 120), 0, 0.8))


def _marsh(r):
    img = _paint((88, 88, 52), (band(r, 512, 30, 200), 0.14))
    img = _mix(img, (56, 58, 46), np.clip(band(r, 512, 8, 30) - 0.5, 0, 1) * 0.75)
    return _mix(img, (120, 118, 66), np.clip(band(r, 512, 30, 120) - 1.0, 0, 1) * 0.6)


def _moss(r):
    """Tundra: moss and lichen between stones."""
    img = _paint((104, 100, 74), (band(r, 512, 40, 220), 0.10))
    img = _mix(img, (90, 98, 58), np.clip(band(r, 512, 12, 40), 0, 1) * 0.55)
    img = _mix(img, (128, 88, 62), np.clip(band(r, 512, 16, 60) - 1.1, 0, 1) * 0.5)
    return _mix(img, (148, 146, 138), np.clip(band(r, 512, 24, 70) - 1.3, 0, 1) * 0.9)


def _desert(r):
    """Hard sand with small stones."""
    img = _paint((184, 156, 116), (band(r, 512, 60, 250), 0.045), (band(r, 512, 8, 26), 0.025))
    img = _mix(img, (142, 118, 88), np.clip(band(r, 512, 50, 160) - 1.7, 0, 1) * 0.8)
    return _mix(img, (208, 184, 146), np.clip(band(r, 512, 10, 40) - 1.0, 0, 1) * 0.35)


def _fence(r):
    """Close boards, 1.8 m square: 12 upright boards between two posts, darker towards the ground."""
    n = 256
    x = np.arange(n) * 12 / n
    streaks = np.asarray(Image.fromarray((r.random((16, n)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), float) / 255 - 0.5
    img = _paint((138, 110, 80), (r.normal(0, 1, 12)[x.astype(int)][None, :].repeat(n, 0), 0.07), (streaks, 0.16))
    img = _mix(img, (52, 40, 30), ((x % 1 < 0.07) | (x % 1 > 0.95))[None, :].repeat(n, 0) * 0.85)
    y = np.linspace(0, 1, n)[:, None]
    img = _mix(img, (84, 78, 62), np.clip((y - 0.86) * 5, 0, 1).repeat(n, 1) * 0.55)
    return _mix(img, (60, 46, 34), (np.abs(y - 0.03) < 0.012).repeat(n, 1) * 0.7)


def _hedge(r):
    leaf = band(r, 512, 34, 120)
    img = _paint((58, 78, 36), (leaf, 0.24), (band(r, 512, 8, 30), 0.10))
    img = _mix(img, (24, 32, 16), np.clip(-leaf - 0.75, 0, 1) * 0.8)
    return _mix(img, (104, 126, 58), np.clip(leaf - 1.3, 0, 1) * 0.6)


def _crown(base, dark):
    """Foliage seen from far away."""
    def make(r):
        clump = band(r, 256, 7, 26)
        img = _paint(base, (clump, 0.16), (band(r, 256, 26, 110), 0.16))
        return _mix(img, dark, np.clip(-clump - 0.3, 0, 1) * 0.75)
    return make


def _track(sleeper, grain):
    """Four sleepers in ballast, seen from above: 2.4 m along the rails, 4.2 m across."""
    def make(r):
        n = 512
        img = np.array(Image.fromarray(np.clip(_gravel(r), 0, 255).astype(np.uint8)).resize((n, n)), float) * 0.86
        x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
        on = (np.abs((x * 4) % 1 - 0.5) < 0.21) & (np.abs(y - 0.5) < 0.31)
        rim = (np.abs((x * 4) % 1 - 0.5) < 0.25) & (np.abs(y - 0.5) < 0.32) & ~on
        img[rim] *= 0.6
        img[on] = _paint(sleeper, (band(r, n, 20, 90), grain))[on]
        rust = np.exp(-((np.abs(y - 0.5) - 0.179) / 0.03) ** 2)
        return _mix(img, (104, 72, 50), rust * 0.35)
    return make


GROUND = {
    "track": _track((146, 143, 136), 0.05), "track_wood": _track((74, 62, 52), 0.14),
    "rail": _soil((150, 150, 148), 0.03), "rust": _soil((92, 62, 46), 0.06),
    "y_leaves": _crown((52, 68, 32), (15, 22, 11)), "y_shrub": _crown((84, 88, 52), (40, 42, 26)), "y_needles": _crown((36, 50, 30), (15, 23, 14)), "y_snowy": _crown((190, 200, 208), (52, 66, 58)),
    "y_fence": _fence, "y_hedge": _hedge,
    "road": _road, "lot": _lot, "parking": _bays, "zebra": _zebra,
    "mark_white": _mark((216, 215, 208)), "mark_yellow": _mark((206, 160, 44)),
    "sidewalk": lambda r: _slabs(r, 512, (160, 156, 148), 3, 3, 0.0, 5, 0.018, 0.035),
    "drive": lambda r: _slabs(r, 256, (150, 147, 140), 2, 2, 0.0, 2.5, 0.014, 0.035),
    "concrete": lambda r: _slabs(r, 256, (146, 143, 136), 2, 2, 0.0, 2, 0.016, 0.035),
    "paving": lambda r: _slabs(r, 512, (138, 131, 122), 16, 20, 0.5, 4, 0.07, 0.05, 0.6),
    "cobble": lambda r: _slabs(r, 512, (112, 107, 102), 24, 24, 0.5, 4, 0.09, 0.06, 0.55),
    "wall": lambda r: _slabs(r, 256, (138, 132, 122), 4, 8, 0.5, 2.5, 0.06, 0.06, 0.6),
    "bridge": lambda r: _paint((152, 149, 142), (band(r, 256, 40, 128), 0.035), (band(r, 256, 12, 40), 0.015)),
    "curb": lambda r: _paint((174, 171, 163), (band(r, 256, 30, 128), 0.045)),
    "grass": _grass, "forest": _forest, "gravel": _gravel, "rock": _rock, "water": _water, "pool": _pool,
    "snow": _snow, "meadow": _meadow, "scrub": _scrub, "field": _field, "marsh": _marsh, "moss": _moss, "desert": _desert,
    "dirt": _soil((122, 102, 76), 0.09), "sand": _soil((198, 180, 142), 0.045), "seabed": _soil((116, 108, 84), 0.08),
    "chalk": _mark((214, 216, 206)), "bark": _gravel_of((124, 88, 58)),
    "court_blue": _soil((62, 92, 122), 0.02), "court_green": _soil((66, 104, 78), 0.02), "track_red": _soil((116, 64, 60), 0.03), "track_blue": _soil((62, 88, 118), 0.03), "track_grey": _soil((92, 92, 94), 0.03),
    "turf": _soil((54, 84, 50), 0.035), "turf_dark": _soil((44, 70, 44), 0.035), "chalk_yellow": _mark((196, 172, 62)),
    "planks": _planks, "steel": _soil((92, 98, 102), 0.02),
}


def ground_texture(name: str) -> np.ndarray:
    return np.clip(GROUND[name](rng_for(name)), 0, 255).astype(np.uint8)


def mipmaps(img: np.ndarray) -> list[np.ndarray]:
    out = [img]
    while min(out[-1].shape[:2]) > 4:
        a = out[-1].astype(np.uint16)
        out.append(((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8))
    return out


def bc1(img: np.ndarray) -> bytes:
    """Encode an RGB image (sides multiple of 4) as BC1 by principal-axis range fit."""
    h, w = img.shape[:2]
    b = img[..., :3].reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    mean = b.mean(1, keepdims=True)
    d = b - mean
    cov = np.einsum("nij,nik->njk", d, d)
    ax = np.ones((len(b), 3), np.float32)
    for _ in range(6):
        ax = np.einsum("nij,nj->ni", cov, ax) + 1e-6
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    t = np.einsum("nij,nj->ni", d, ax)
    lo, hi = t.min(1), t.max(1)
    c0, c1 = mean[:, 0] + ax * hi[:, None], mean[:, 0] + ax * lo[:, None]

    def q565(c):
        q = np.clip(np.round(c * (31, 63, 31) / 255), 0, (31, 63, 31)).astype(np.uint32)
        return (q[:, 0] << 11) | (q[:, 1] << 5) | q[:, 2]

    def un(q):
        return np.stack(((q >> 11) * 255 / 31, ((q >> 5) & 63) * 255 / 63, (q & 31) * 255 / 31), 1)

    a, z = q565(c0), q565(c1)
    a, z = np.maximum(a, z), np.minimum(a, z)
    p0, p1 = un(a), un(z)
    pal = np.stack((p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3), 1)
    idx = ((b[:, :, None] - pal[:, None]) ** 2).sum(-1).argmin(-1).astype(np.uint32)
    idx[a == z] = 0
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.empty(len(b), dtype=[("a", "<u2"), ("b", "<u2"), ("i", "<u4")])
    out["a"], out["b"], out["i"] = a, z, bits
    return out.tobytes()


def bc3(img: np.ndarray) -> bytes:
    """RGBA as BC3: eight-step alpha from 0 to 255 in front of ordinary BC1 colour."""
    h, w = img.shape[:2]
    a = img[..., 3].reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16).astype(int)
    level = np.round(a / 255 * 7).astype(int)
    code = np.where(level == 7, 0, np.where(level == 0, 1, 8 - level)).astype(np.uint64)      # a0 = 255, a1 = 0
    bits = (code << (3 * np.arange(16, dtype=np.uint64))).sum(1).astype("<u8")
    alpha = np.column_stack((np.full(len(a), 255, np.uint8), np.zeros(len(a), np.uint8), bits.view(np.uint8).reshape(-1, 8)[:, :6]))
    return np.column_stack((alpha, np.frombuffer(bc1(img), np.uint8).reshape(-1, 8))).astype(np.uint8).tobytes()


def to_gta(img: np.ndarray) -> tuple[int, int, str, list[bytes]]:
    """Encode for rsc.ytd. The chain stops at 8 px, so three 256 px textures fill a 128 KB page."""
    mips = [m for m in mipmaps(img) if min(m.shape[:2]) >= 8]
    if img.shape[2] == 4:
        return img.shape[1], img.shape[0], "BC3", [bc3(m) for m in mips]
    return img.shape[1], img.shape[0], "BC1", [bc1(m) for m in mips]
