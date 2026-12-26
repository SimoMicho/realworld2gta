"""Procedural building textures: walls, roofs, trim, and atlases of windows, doors and signs.

Names start with "b_". Walls and roofs tile in metres (`metres(name)` per repeat); atlases
are cut with `cell(name, column, row)`. Variation is per brick or board, never low-frequency,
because soft blotches repeat visibly on long walls.
"""
from __future__ import annotations

import functools
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import places
from .textures import rng_for

# material: (pattern, main colour, second colour)
WALLS = {
    "brick_red": ("brick", (138, 68, 52), (176, 166, 152)),
    "brick_dark": ("brick", (96, 56, 48), (138, 130, 122)),
    "brick_brown": ("brick", (120, 82, 62), (160, 148, 134)),
    "brick_orange": ("brick", (164, 92, 62), (186, 176, 160)),
    "brick_buff": ("brick", (186, 160, 118), (198, 188, 170)),
    "brick_grey": ("brick", (126, 122, 118), (164, 160, 154)),
    "brick_white": ("brick", (208, 204, 194), (190, 186, 176)),
    "siding_white": ("siding", (216, 214, 206), None),
    "siding_cream": ("siding", (208, 194, 160), None),
    "siding_grey": ("siding", (146, 150, 152), None),
    "siding_blue": ("siding", (110, 132, 150), None),
    "siding_navy": ("siding", (62, 78, 98), None),
    "siding_sage": ("siding", (138, 150, 124), None),
    "siding_yellow": ("siding", (206, 178, 108), None),
    "siding_red": ("siding", (132, 58, 48), None),
    "siding_tan": ("siding", (172, 150, 122), None),
    "siding_wood": ("siding", (124, 88, 60), None),
    "siding_brown": ("siding", (92, 66, 50), None),
    "shake_brown": ("shake", (126, 98, 74), None),
    "shake_grey": ("shake", (128, 126, 120), None),
    "batten_white": ("batten", (210, 208, 200), None),
    "batten_green": ("batten", (84, 102, 88), None),
    "batten_black": ("batten", (62, 62, 62), None),
    "stucco_white": ("stucco", (218, 214, 204), None),
    "stucco_cream": ("stucco", (212, 196, 160), None),
    "stucco_ochre": ("stucco", (204, 164, 98), None),
    "stucco_pink": ("stucco", (204, 158, 138), None),
    "stucco_grey": ("stucco", (166, 164, 158), None),
    "stucco_green": ("stucco", (164, 176, 148), None),
    "stucco_blue": ("stucco", (150, 170, 184), None),
    "stucco_terracotta": ("stucco", (184, 112, 80), None),
    "stucco_tan": ("stucco", (190, 164, 128), None),
    "stone_lime": ("ashlar", (196, 186, 162), (150, 142, 124)),
    "stone_sand": ("ashlar", (182, 152, 112), (136, 112, 84)),
    "stone_grey": ("ashlar", (142, 140, 134), (104, 102, 98)),
    "stone_brown": ("ashlar", (124, 86, 66), (90, 64, 52)),
    "rubble_grey": ("rubble", (140, 134, 124), (104, 98, 90)),
    "concrete_light": ("panel", (178, 176, 170), None),
    "concrete_dark": ("panel", (124, 122, 118), None),
    "metal_white": ("ribbed", (200, 202, 200), None),
    "metal_grey": ("ribbed", (138, 144, 148), None),
    "metal_blue": ("ribbed", (82, 110, 138), None),
    "metal_green": ("ribbed", (92, 116, 98), None),
    "metal_tan": ("ribbed", (176, 162, 134), None),
    "metal_red": ("ribbed", (132, 60, 50), None),
    "glass_blue": ("curtain", (74, 104, 128), (70, 76, 82)),
    "glass_green": ("curtain", (78, 112, 108), (92, 96, 96)),
    "glass_grey": ("curtain", (92, 100, 108), (52, 54, 58)),
    "glass_bronze": ("curtain", (104, 88, 72), (58, 48, 42)),
    "glass_house": ("panes", (150, 176, 168), (222, 224, 218)),
}
ROOFS = {
    "shingle_charcoal": ("shingle", (74, 74, 76)), "shingle_brown": ("shingle", (104, 84, 68)),
    "shingle_grey": ("shingle", (122, 120, 116)), "shingle_green": ("shingle", (80, 94, 84)),
    "shingle_red": ("shingle", (118, 72, 60)), "shake": ("shingle", (128, 106, 82)),
    "slate": ("slate", (84, 90, 98)), "slate_dark": ("slate", (62, 64, 70)),
    "tile_red": ("tile", (146, 84, 66)), "tile_orange": ("tile", (168, 108, 80)),
    "tile_brown": ("tile", (118, 74, 58)), "tile_dark": ("tile", (82, 76, 74)),
    "seam_grey": ("seam", (142, 148, 152)), "seam_green": ("seam", (98, 132, 116)), "seam_red": ("seam", (130, 58, 48)),
    "flat_light": ("flat", (184, 182, 176)), "flat_grey": ("flat", (128, 126, 122)), "flat_gravel": ("gravel", (142, 134, 122)),
}
TRIMS = {
    "white": (220, 218, 210), "cream": (212, 200, 172), "grey": (134, 136, 136), "dark": (58, 60, 62),
    "bronze": (82, 68, 54), "wood": (126, 90, 60), "darkwood": (82, 58, 42), "green": (58, 84, 68),
    "blue": (62, 88, 116), "red": (126, 48, 42), "stone": (190, 182, 164), "concrete": (158, 155, 148),
    "steel": (164, 168, 170), "black": (38, 38, 40), "frost": (164, 182, 186),
    "navy": (34, 46, 74), "yellow": (196, 160, 40),
}
AWNINGS = {"red": (150, 44, 40), "green": (48, 92, 66), "blue": (50, 78, 122), "black": (50, 50, 52), "tan": (188, 162, 116)}
_METRES = {"brick": 2.4, "siding": 2.4, "shake": 2.6, "batten": 2.4, "stucco": 3.0, "ashlar": 3.2, "rubble": 3.0,
           "panel": 3.0, "ribbed": 2.4, "shingle": 3.2, "slate": 3.0, "tile": 2.4, "seam": 3.2, "panes": 3.0, "flat": 6.0, "gravel": 4.0}
# atlas: (columns, rows) of cells
ATLAS = {"b_win_white": (4, 4), "b_win_dark": (4, 4), "b_win_wood": (4, 4), "b_shop": (4, 2), "b_door": (8, 2),
         "b_garage": (2, 2)}
ATLAS |= {f"b_sign_{tongue}{page}": (1, places.ROWS) for tongue in places.WORDS for page in range((len(places.SIGN_USES) - 1) // places.ROWS + 1)}
SASHES = ("double", "grid", "casement", "single")        # window atlas rows


def pattern(name: str) -> str:
    return (WALLS.get(name[4:]) or ROOFS.get(name[4:]) or ("plain",))[0]


@functools.lru_cache(None)
def metres(name: str) -> float:
    """Size in metres of one repeat of a tiling texture (1 for atlases, whose UVs are ready-made)."""
    if name in ATLAS or name.startswith(("b_l_", "n_")) or pattern(name) == "curtain":
        return 1.0
    return _METRES.get(pattern(name), 1.0)


def nearest_trim(wall: str, lighter: float = 1.08) -> str:
    """The plain trim closest in colour to a wall, a little lighter: corner stones match their house."""
    c = np.array((WALLS.get(wall[4:]) or ("", (190, 182, 164)))[1], float) * lighter
    return min(("white", "cream", "grey", "stone", "concrete", "wood", "red"), key=lambda t: float(np.abs(np.array(TRIMS[t]) - c).sum()))


def cell(name: str, col: int, row: int) -> tuple[float, float, float, float]:
    """UV rectangle (u0, v0, u1, v1) of an atlas cell, inset so mipmaps do not bleed; v0 is the top."""
    c, r = ATLAS[name]
    e = 0.006
    return (col % c) / c + e, (row % r) / r + e, (col % c + 1) / c - e, (row % r + 1) / r - e


# ---------------------------------------------------------------- patterns

def _flat(size, color, r, grain):
    """Plain colour with per-pixel grain, slightly softened so it does not sparkle."""
    g = r.standard_normal((size, size, 1))
    g = (g + np.roll(g, 1, 0) + np.roll(g, 1, 1)) / 1.7
    return np.asarray(color, float) * (1 + grain * g)


def _rows(size, courses):
    y = np.arange(size) * courses / size
    return y.astype(int), y % 1


def _blocks(size, r, courses, per_row, stagger, tone):
    """Running-bond layout: (tone per pixel, fraction across block, fraction down the course)."""
    row, fy = _rows(size, courses)
    shift = np.array([stagger(i) for i in range(courses)])[row]
    x = (np.arange(size)[None] * per_row / size + shift[:, None]) % per_row
    col = x.astype(int)
    tones = 1 + tone * r.standard_normal((courses, per_row)).clip(-2, 2)
    return tones[row[:, None], col], x % 1, np.broadcast_to(fy[:, None], x.shape)


def _brick(r, c, mortar, size=512):
    tone, fx, fy = _blocks(size, r, 32, 10, lambda i: 0.5 * (i % 2), 0.085)
    img = _flat(size, c, r, 0.05) * tone[..., None]
    img[fy > 0.78] *= 0.86
    joint = (fy < 0.13) | (fx < 0.045)
    img[joint] = (_flat(size, mortar, r, 0.05) * 0.92)[joint]
    return img


def _siding(r, c, _, size=256):
    row, fy = _rows(size, 16)
    tone = (1 + 0.018 * r.standard_normal(16))[row] * (0.95 + 0.08 * fy)
    tone[fy < 0.1] = 0.60
    return _flat(size, c, r, 0.012) * tone[:, None, None]


def _shake(r, c, _, size=256):
    tone, fx, fy = _blocks(size, r, 12, 18, lambda i: (i * 0.37) % 1, 0.10)
    img = _flat(size, c, r, 0.04) * tone[..., None] * (0.92 + 0.12 * fy)[..., None]
    img[(fy < 0.1) | (fx < 0.08)] *= 0.6
    return img


def _batten(r, c, _, size=256):
    x = np.arange(size) * 8 / size % 1
    tone = np.where(x < 0.14, 1.06, 0.97)
    tone[(x >= 0.14) & (x < 0.19)] = 0.66
    return _flat(size, c, r, 0.014) * tone[None, :, None]


def _stucco(r, c, _, size=256):
    return _flat(size, c, r, 0.026)


def _ashlar(r, c, joint, size=512):
    tone, fx, fy = _blocks(size, r, 10, 6, lambda i: 0.5 * (i % 2), 0.055)
    img = _flat(size, c, r, 0.04) * tone[..., None]
    img[(fy < 0.09) | (fx < 0.035)] *= 1.07
    j = (fy < 0.045) | (fx < 0.018)
    img[j] = (_flat(size, joint, r, 0.04))[j]
    return img


def _rubble(r, c, joint, size=512):
    n = 11
    gy, gx = np.mgrid[0:n, 0:n]
    pts = (np.stack((gx + (gy % 2) * 0.5, gy), -1) + r.random((n, n, 2)) * 0.7).reshape(-1, 2) * size / n
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    best, second, who = np.full((size, size), 1e9), np.full((size, size), 1e9), np.zeros((size, size), int)
    for i, (px, py) in enumerate(pts):
        dx, dy = np.abs(xx - px), np.abs(yy - py)
        d = np.hypot(np.minimum(dx, size - dx) * 0.75, np.minimum(dy, size - dy))
        near = d < best
        second = np.where(near, best, np.minimum(second, d))
        who[near], best = i, np.where(near, d, best)
    img = _flat(size, c, r, 0.05) * (1 + 0.10 * r.standard_normal(len(pts)).clip(-2, 2))[who][..., None]
    img[second - best < 7] *= 0.82
    j = second - best < 4
    img[j] = _flat(size, joint, r, 0.05)[j]
    return img


def _panel(r, c, _, size=256):
    img = _flat(size, c, r, 0.02)
    img[:3] *= 0.62
    img[:, :3] *= 0.62
    img[3:5] *= 1.08
    for y in (64, 192):
        for x in (64, 192):
            img[y - 2:y + 2, x - 2:x + 2] *= 0.7
    return img


def _ribbed(r, c, _, size=256):
    x = np.arange(size) * 12 / size % 1
    tone = np.select([x < 0.12, x < 0.5, x < 0.62], [1.12, 1.0, 0.72], 0.93)
    img = _flat(size, c, r, 0.008) * tone[None, :, None]
    img[:2] *= 0.8
    return img


def _curtain(r, c, frame, size=512):
    """Four panes by two storeys; every pane reflects a little differently."""
    img = np.empty((size, size, 3))
    h, w = size // 2, size // 4
    ramp = np.linspace(1.30, 0.80, h)[:, None, None]
    for j in range(2):
        for i in range(4):
            pane = np.broadcast_to(np.asarray(c, float) * ramp * (1 + 0.10 * r.standard_normal()), (h, w, 3)).copy()
            pane[:int(h * r.choice((0.0, 0.0, 0.25, 0.4)))] += 22        # blinds behind the glass
            pane[int(h * 0.80):] = np.asarray(c, float) * 0.62          # spandrel
            pane[int(h * 0.80):int(h * 0.80) + 5] = frame
            pane[-6:] = frame
            pane[:, :3] = frame
            pane[:, -3:] = frame
            img[j * h:(j + 1) * h, i * w:(i + 1) * w] = pane
    return img


def _panes(r, c, frame, size=256):
    """Greenhouse glass in thin white bars."""
    img = _flat(size, c, r, 0.02) * np.repeat(np.repeat(1 + 0.07 * r.standard_normal((4, 4)), size // 4, 0), size // 4, 1)[..., None]
    y, x = np.mgrid[0:size, 0:size] % (size // 4)
    img[(x < 5) | (y < 5)] = frame
    return img


def _shingle(r, c, _, size=512):
    tone, fx, fy = _blocks(size, r, 20, 11, lambda i: (i * 0.41) % 1, 0.085)
    img = _flat(size, c, r, 0.07) * tone[..., None]
    img[fy > 0.86] *= 0.66
    img[fx < 0.04] *= 0.78
    return img


def _slate(r, c, _, size=512):
    tone, fx, fy = _blocks(size, r, 16, 14, lambda i: 0.5 * (i % 2), 0.07)
    img = _flat(size, c, r, 0.03) * tone[..., None]
    img[fy > 0.9] *= 0.6
    img[fx < 0.06] *= 0.72
    return img


def _tile(r, c, _, size=512):
    tone, fx, fy = _blocks(size, r, 8, 12, lambda i: 0, 0.07)
    wave = 0.70 + 0.42 * np.sin(np.pi * fx) ** 0.7
    img = _flat(size, c, r, 0.035) * (tone * wave * (0.92 + 0.12 * fy))[..., None]
    img[fy > 0.91] *= 0.58
    return img


def _seam(r, c, _, size=256):
    x = np.arange(size) * 8 / size % 1
    return _flat(size, c, r, 0.01) * np.select([x < 0.06, x < 0.12], [1.18, 0.68], 1.0)[None, :, None]


def _membrane(r, c, _, size=256):
    img = _flat(size, c, r, 0.025)
    img[:, :2] *= 0.86
    img[:, size // 2:size // 2 + 2] *= 0.86
    return img


def _gravel(r, c, _, size=256):
    return _flat(size, c, r, 0.11)


def _plain(r, c, _, size=64):
    return _flat(size, c, r, 0.012)


_PATTERN = {"brick": _brick, "siding": _siding, "shake": _shake, "batten": _batten, "stucco": _stucco, "ashlar": _ashlar,
            "rubble": _rubble, "panel": _panel, "ribbed": _ribbed, "curtain": _curtain, "panes": _panes, "shingle": _shingle, "slate": _slate,
            "tile": _tile, "seam": _seam, "flat": _membrane, "gravel": _gravel}


# ---------------------------------------------------------------- atlases

def _rect(img, x0, y0, x1, y1, c):
    img[int(y0):int(y1), int(x0):int(x1)] = c


def _glass(h, w, r, base=(52, 64, 76)):
    """Dark glass: bright sky at the top, a faint skyline, soft diagonal streaks."""
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    sky = np.clip(1.0 - y * w / h * 1.0 - y * 0.55, 0, 1)
    streak = 0.10 * (np.sin((x * 1.0 + y * 0.7) * 9 + r.random() * 6) > 0.55)
    return np.asarray(base, float) * (0.75 + 0.95 * sky + streak)[..., None]


def _interior(img, kind, r):
    h, w = img.shape[:2]
    cloth = np.array(((196, 188, 170), (178, 172, 160), (170, 150, 128), (186, 192, 196))[r.integers(4)], float)
    if kind == 1:                                           # curtains drawn to the sides
        for x0, x1 in ((0, 0.26), (0.74, 1)):
            a, b = int(x0 * w), int(x1 * w)
            fold = 0.72 + 0.14 * np.sin(np.arange(b - a) / w * 70)
            img[:, a:b] = img[:, a:b] * 0.25 + (cloth * fold[:, None]) * 0.66
    elif kind == 2:                                         # blind half down
        b = int(h * 0.46)
        slat = np.where(np.arange(b) % 8 < 2, 0.62, 0.80)
        img[:b] = img[:b] * 0.2 + cloth * slat[:, None, None] * 0.8
    elif kind == 3:                                         # net curtain
        fold = 0.55 + 0.08 * np.sin(np.arange(w) / w * 60)
        img[:] = img * 0.5 + cloth * fold[None, :, None] * 0.42
    return img


def _window(style, kind, frame, r, h=128, w=128, behind=None):
    f = np.asarray(frame, float)
    img = _interior(_glass(h, w, r) if behind is None else behind, kind, r)
    m, b = 4, 9
    if style == "double":
        _rect(img, 0, h * 0.5 - 4, w, h * 0.5 + 4, f)
        _rect(img, 0, h * 0.5 + 4, w, h * 0.5 + 7, f * 0.35)
    elif style == "grid":
        for k in (1, 2):
            _rect(img, w * k / 3 - m / 2, 0, w * k / 3 + m / 2, h, f * 0.95)
        for k in (1, 3):
            _rect(img, 0, h * k / 4 - m / 2, w, h * k / 4 + m / 2, f * 0.95)
        _rect(img, 0, h * 0.5 - 4, w, h * 0.5 + 4, f)
    elif style == "casement":
        _rect(img, w * 0.5 - 7, 0, w * 0.5 + 7, h, f)
        _rect(img, w * 0.5 - 1, 0, w * 0.5 + 1, h, f * 0.5)
        _rect(img, 0, h * 0.30 - 3, w, h * 0.30 + 3, f)
    shadow = np.ones((h, w))
    shadow[b:b + 7, b:-b] = 0.55                            # the reveal shades the top and one side
    shadow[b:-b, b:b + 4] *= 0.7
    img *= shadow[..., None]
    for x in ((0, 0, w, b), (0, h - b, w, h), (0, 0, b, h), (w - b, 0, w, h)):
        _rect(img, *x, f)
    return img


def _grid(name, h, w, draw):
    """Fill an atlas from draw(column, row) -> h x w image."""
    cols, rows = ATLAS[name]
    return np.vstack([np.hstack([draw(c, k) for c in range(cols)]) for k in range(rows)])


def _shop(col, row, r, h=256, w=256):
    """A lit shop window: back wall, ceiling lights, shelves or counters with goods."""
    wall = np.array(((150, 128, 100), (120, 128, 132), (164, 156, 140), (104, 88, 80))[(col + row) % 4], float)
    img = np.broadcast_to(wall * 0.62, (h, w, 3)).copy() * np.linspace(1.15, 0.7, h)[:, None, None]
    _rect(img, 0, h * 0.86, w, h, wall * 0.35)
    for k in range(3):
        cx = w * (k + 0.5) / 3
        _rect(img, cx - 16, h * 0.08, cx + 16, h * 0.105, (236, 226, 196))
    goods = np.array(((168, 70, 58), (70, 104, 138), (196, 164, 84), (92, 128, 92), (206, 200, 188), (74, 66, 62)), float)
    for shelf in ((0.36, 0.52, 0.68, 0.84) if row == 0 else (0.80,)):
        _rect(img, 10, h * shelf, w - 10, h * shelf + 4, wall * 0.3)
        x = 14.0
        while x < w - 26:
            gw, gh = r.uniform(8, 24), r.uniform(0.05, 0.115) * h * (1 if row == 0 else 2.6)
            _rect(img, x, h * shelf - gh, x + gw, h * shelf, goods[r.integers(6)] * r.uniform(0.5, 0.95))
            x += gw + r.uniform(2, 14 if row == 0 else 34)
    return img * 0.72 + _glass(h, w, r) * 0.42


def _door(col, row, r, h=256, w=128):
    colors = ((122, 44, 38), (44, 66, 92), (52, 76, 60), (48, 46, 46), (206, 202, 192), (118, 80, 52), (88, 60, 44), (150, 116, 60))
    if row == 0:
        c = np.array(colors[col], float)
        img = _flat(256, c, r, 0.012)[:h, :w]
        panels = [(0.16, 0.10, 0.84, 0.40), (0.16, 0.48, 0.46, 0.90), (0.54, 0.48, 0.84, 0.90)] if col % 2 else \
            [(0.16, 0.08, 0.46, 0.30), (0.54, 0.08, 0.84, 0.30), (0.16, 0.36, 0.46, 0.62), (0.54, 0.36, 0.84, 0.62),
             (0.16, 0.68, 0.46, 0.92), (0.54, 0.68, 0.84, 0.92)]
        for i, (x0, y0, x1, y1) in enumerate(panels):
            _rect(img, x0 * w, y0 * h, x1 * w, y1 * h, c * 0.6)
            _rect(img, x0 * w + 3, y0 * h + 3, x1 * w, y1 * h, c * 1.12)
            _rect(img, x0 * w + 3, y0 * h + 3, x1 * w - 3, y1 * h - 3, c * 0.94)
            if (col % 2 and i == 0) or (not col % 2 and i < 2):
                a, b, d, e = int(y0 * h) + 5, int(y1 * h) - 5, int(x0 * w) + 5, int(x1 * w) - 5
                img[a:b, d:e] = _glass(b - a, e - d, r)
        _rect(img, w * 0.88, h * 0.50, w * 0.94, h * 0.54, (190, 170, 110))
    elif col < 4:                                           # glazed shop door
        f = np.array(((56, 58, 62), (200, 198, 190), (112, 78, 52), (60, 80, 66))[col], float)
        img = np.broadcast_to(f, (h, w, 3)).copy()
        img[14:h - 40, 14:w - 14] = _glass(h - 54, w - 28, r, (66, 74, 80))
        _rect(img, 16, h * 0.50, w - 16, h * 0.50 + 7, (178, 178, 172))
    elif col < 6:                                           # steel service door
        c = np.array(((112, 118, 122), (126, 106, 84))[col - 4], float)
        img = _flat(256, c, r, 0.012)[:h, :w]
        _rect(img, 0, 0, 4, h, c * 0.6)
        _rect(img, w - 4, 0, w, h, c * 0.6)
        _rect(img, w * 0.8, h * 0.5, w * 0.9, h * 0.55, (60, 60, 62))
    else:                                                   # tall double timber door
        c = np.array(((96, 62, 40), (64, 48, 40))[col - 6], float)
        img = _flat(256, c, r, 0.03)[:h, :w] * np.where(np.arange(w) % 16 < 2, 0.7, 1.0)[None, :, None]
        _rect(img, w / 2 - 2, 0, w / 2 + 2, h, c * 0.35)
        for y in (0.2, 0.8):
            _rect(img, 6, y * h, w - 6, y * h + 6, (44, 42, 42))
    return img


def _garage(col, row, r, h=256, w=256):
    c = np.array(((214, 212, 204), (112, 84, 62), (150, 154, 156), (96, 104, 112))[row * 2 + col], float)
    img = _flat(h, c, r, 0.01)
    if row == 0:                                            # sectional door with panels
        for j in range(4):
            y = j * h / 4
            _rect(img, 0, y, w, y + 4, c * 0.62)
            for i in range(4):
                x = i * w / 4
                _rect(img, x + 9, y + 16, x + w / 4 - 9, y + h / 4 - 10, c * 0.72)
                _rect(img, x + 12, y + 19, x + w / 4 - 9, y + h / 4 - 10, c * 1.03)
                if j == 0:
                    img[int(y + 19):int(y + h / 4 - 12), int(x + 12):int(x + w / 4 - 12)] = _glass(33, 40, r)
    else:                                                   # roller shutter
        y = np.arange(h) % 12
        img *= np.select([y < 2, y < 5], [0.62, 1.10], 0.95)[:, None, None]
        _rect(img, 0, h - 14, w, h, c * 0.5)
    return img


BOARDS = (((128, 40, 36), (240, 230, 204)), ((36, 62, 92), (236, 238, 240)), ((46, 78, 58), (238, 228, 196)), ((44, 44, 46), (232, 206, 130)), ((214, 204, 176), (92, 48, 36)),
          ((168, 116, 44), (252, 246, 232)), ((98, 68, 48), (238, 222, 190)), ((70, 98, 108), (240, 242, 240)), ((232, 230, 224), (168, 38, 34)), ((232, 230, 224), (34, 74, 128)))
COLOURS = {"police": 1, "fire": 0, "hospital": 8, "pharmacy": 2, "bank": 1, "fuel": 0, "butcher": 0, "flowers": 2, "post": 9, "doctor": 9, "tattoo": 3, "jewelry": 3, "bar": 3, "convenience": 0}


def _sign(tongue, page, row, h=64, w=512):
    """Sign board that says what the place is, in the language of the country."""
    k = page * places.ROWS + row
    use = places.SIGN_USES[k] if k < len(places.SIGN_USES) else ""
    ground, ink = BOARDS[COLOURS.get(use, k * 7 % len(BOARDS))]
    img = np.broadcast_to(np.asarray(ground, float), (h, w, 3)).copy()
    for a in ((5, 4, w - 5, 6), (5, h - 6, w - 5, h - 4), (5, 4, 7, h - 4), (w - 7, 4, w - 5, h - 4)):
        _rect(img, *a, np.asarray(ink, float) * 0.85)
    return _write(img, places.lettering(tongue, page, row), (26, 11, w - 26, h - 12), ink) if use else img


def _hvac(r, size=256):
    c = np.array((166, 168, 166), float)
    img = _flat(size, c, r, 0.012)
    img[:4] *= 0.7
    img[:, :4] *= 0.7
    y = np.arange(150) % 10
    img[40:190, 20:116] = (c * 0.55)[None] * np.where(y < 5, 1.25, 0.55)[:, None, None]
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.hypot(xx - 186, yy - 114)
    img[d < 52] = c * 0.35
    img[(d < 52) & (d % 9 < 2)] = c * 0.8
    return img


def _write(img, text, box, color, bold=True):
    """Letter a sign: the text fills the box (x0, y0, x1, y1) as well as it can. The font that comes with Pillow has no
    accented letters, so the accents are drawn."""
    x0, y0, x1, y1 = box
    plain, marks = "", []
    for ch in unicodedata.normalize("NFD", text.replace("Ł", "L\u0335").replace("Ø", "O\u0335")):
        if unicodedata.combining(ch) or ch == "\u0335":
            marks.append((len(plain) - 1, ch))
        else:
            plain += ch
    canvas = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    pen, size = ImageDraw.Draw(canvas), int((y1 - y0) * 1.25)
    ink, ring = tuple(int(v) for v in color), 0
    while size > 6:
        font, ring = ImageFont.load_default(size), size // 22 if bold else 0
        a, b, c, d = pen.textbbox((0, 0), plain, font=font, stroke_width=ring)
        if c - a <= x1 - x0 and d - b <= (y1 - y0) * (0.84 if marks else 1.0):
            break
        size -= 1
    x, y = (x0 + x1 - a - c) / 2, (y1 - d if marks else (y0 + y1 - b - d) / 2)
    pen.text((x, y), plain, font=font, fill=ink, stroke_width=ring, stroke_fill=ink)
    e, thick = size * 0.10, max(2, size // 9)
    for i, mark in marks:
        m = x + (font.getlength(plain[:i]) + font.getlength(plain[:i + 1])) / 2
        top, foot = y + b - 1.5 * e, y + d
        lines = {"\u0301": [(-0.6, 0.6, 0.9, -0.7)], "\u0300": [(-0.9, -0.7, 0.6, 0.6)], "\u0302": [(-1.2, 0.6, 0, -0.7), (0, -0.7, 1.2, 0.6)], "\u030c": [(-1.2, -0.7, 0, 0.6), (0, 0.6, 1.2, -0.7)],
                 "\u0303": [(-1.3, 0.3, -0.4, -0.3), (-0.4, -0.3, 0.4, 0.3), (0.4, 0.3, 1.3, -0.3)]}.get(mark, [])
        for p, q, r, t in lines:
            pen.line((m + p * e, top + q * e, m + r * e, top + t * e), fill=ink, width=thick)
        for dx in {"\u0308": (-1.1, 1.1), "\u0307": (0,), "\u030a": (0,)}.get(mark, ()):
            pen.ellipse((m + dx * e - thick * 0.7, top - thick * 0.7, m + dx * e + thick * 0.7, top + thick * 0.7), fill=ink)
        if mark in "\u0327\u0328":
            pen.line((m, foot - 1, m + (-e if mark == "\u0327" else e), foot + e * 1.2), fill=ink, width=thick)
        elif mark == "\u0335":
            pen.line((m - 2.2 * e, (top + foot) / 2 + e * 1.5, m + 0.6 * e, (top + foot) / 2 - e * 0.5), fill=ink, width=thick)
    return np.asarray(canvas).astype(float)


def _price(r, size=256):
    """Board of a gas station with three lit prices."""
    img = np.broadcast_to(np.array((30, 32, 36), float), (size, size, 3)).copy()
    for i, color in enumerate(((240, 70, 50), (240, 70, 50), (90, 220, 110))):
        y = 10 + i * 82
        _rect(img, 8, y, size - 8, y + 74, (14, 15, 17))
        _rect(img, 14, y + 8, 58, y + 66, ((206, 60, 48), (62, 104, 168), (70, 150, 84))[i])
        img = _write(img, ("95", "98", "D")[i], (18, y + 18, 54, y + 56), (240, 240, 236))
        img = _write(img, f"{r.uniform(3.1, 4.9):.2f}", (76, y + 12, size - 20, y + 62), color)
    return img


def _shrink(img, h, w):
    """Area-average an image whose sides are multiples of h and w."""
    k, m = img.shape[0] // h, img.shape[1] // w
    return img[:h * k, :w * m].reshape(h, k, w, m, 3).mean((1, 3))


def _bay(name, size=256):
    """Flat facade for upper floors and distant buildings: one bay by one storey of a wall with its window.

    Name: b_l_<wall>-<trim>-<frame>-<sash row>-<window width %>-<sill %>-<head %> of the bay and storey.
    (No dots: texture names are cut at a dot when a model is written.)
    """
    wall, trim, frame, sash, width, sill, head = name[4:].split("-")
    img = np.resize(_shrink(texture("b_w_" + wall), 128, 128), (128, 128, 3)).astype(float)
    img = np.tile(img, (2, 2, 1))[:size, :size]
    t = np.asarray(TRIMS[trim], float)
    x0, x1 = int(size * (50 - int(width) / 2) / 100), int(size * (50 + int(width) / 2) / 100)
    y0, y1 = int(size * (1 - int(head) / 100)), int(size * (1 - int(sill) / 100))
    _rect(img, x0 - 7, y0 - 9, x1 + 7, y1 + 3, t)
    _rect(img, x0 - 11, y1, x1 + 11, y1 + 7, t * 1.02)
    _rect(img, x0 - 11, y1 + 7, x1 + 11, y1 + 10, img[min(y1 + 14, size - 1), 2] * 0.6)
    win = _window(SASHES[int(sash)], 3 if int(sash) else 1, TRIMS[frame], rng_for(name), 128, 128)
    ys, xs = np.linspace(0, 127, y1 - y0).astype(int), np.linspace(0, 127, x1 - x0).astype(int)
    img[y0:y1, x0:x1] = win[ys][:, xs]
    return img


@functools.lru_cache(None)
def texture(name: str) -> np.ndarray:
    """RGB image for any "b_" material name."""
    r = rng_for(name)
    group, _, key = name[2:].partition("_")
    if group in ("w", "r"):
        kind, c, *rest = (WALLS if group == "w" else ROOFS)[key]
        img = _PATTERN[kind](r, c, rest[0] if rest else None)
    elif group == "t":
        img = _plain(r, TRIMS[key], None)
    elif group == "sh":                                     # louvred shutter leaf, mapped whole
        img = _plain(r, TRIMS[key], None)
        y = np.arange(64) % 6
        img[5:-5, 9:-9] *= np.select([y < 2, y < 4], [0.62, 1.12], 0.92)[5:-5, None, None]
        img[30:34] = np.asarray(TRIMS[key], float)
    elif group == "awn":
        img = _plain(r, AWNINGS[key], None)
        if key != "black":
            img[:, 32:] = _plain(r, (222, 216, 200), None)[:, 32:]
    elif group == "l":
        img = _bay(name)
    elif group == "win":
        frame = TRIMS[key if key != "wood" else "darkwood"]
        img = _grid(name, 128, 128, lambda c, k: _window(SASHES[k], c, frame, r))
    elif group == "shop":
        img = _grid(name, 256, 256, lambda c, k: _shop(c, k, r))
    elif group == "door":
        img = _grid(name, 256, 128, lambda c, k: _door(c, k, r))
    elif group == "garage":
        img = _grid(name, 256, 256, lambda c, k: _garage(c, k, r))
    elif group == "sign":
        img = _grid(name, 64, 512, lambda _, k: _sign(key[:-1], int(key[-1]), k))
    elif group == "lamp":
        img = np.full((64, 64, 3), 250.0)
        img[:4] = img[-4:] = img[:, :4] = img[:, -4:] = 150.0
    elif group == "price":
        img = _price(r)
    else:
        img = _hvac(r)
    return np.clip(img, 0, 255).astype(np.uint8)
