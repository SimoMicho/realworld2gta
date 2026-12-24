"""What shines when it gets dark: windows with somebody at home, shop windows, offices and rooms one can walk into.

The game has a shader for faces that exist at night only (`emissivenight_geomnightonly`), and one that glows by itself at
night (`emissivenight`). So lit windows are pictures a hand's breadth in front of the dark ones, and by day nothing changes.
"""
from __future__ import annotations

import numpy as np

from . import facades

HOMES, FLATS, SHOPS = 0.42, 0.26, 0.85                                    # share of windows with light in the evening
GLOW = {"n_win3": 0.9, "n_win": 1.5, "n_shop": 1.5, "n_curtain": 1.2, "n_b_sign": 0.8, "n_b_lamp": 5.0}       # strength of the light, see `glow`
WARM = ((255, 188, 112), (255, 214, 160), (255, 170, 92), (206, 222, 255))      # colours of lamps, the last one a television


def glow(mat: str) -> float:
    """Strength of a material that shines at night, 0 for others."""
    if mat.startswith("i_"):
        return 5.0 if mat == "i_lamp" else 0.55
    return next((v for k, v in GLOW.items() if mat.startswith(k)), 0.0)


def _chance(p) -> float:
    """The same number between 0 and 1 for the same place, near and far."""
    return float(np.sin(np.dot(np.round(p, 1), (12.9898, 78.233, 37.719))) * 43758.5453 % 1.0)


def windows(sink, lit: list) -> None:
    """Put lit pictures before windows, shop windows and glass facades of a sink. `lit` collects those of the windows for `distant`."""
    for (mat, _), faces in list(sink.faces.items()):
        shop, curtain = mat == "b_shop", facades.pattern(mat) == "curtain" if mat.startswith("b_w_") else False
        own = mat.startswith(("b_sign", "b_lamp"))           # shines as it is
        if not (shop or curtain or own or mat.startswith("b_win")):
            continue
        for pts, uv in faces:
            uv = np.asarray(uv) / 4 if curtain else uv       # four times as many panes before the picture repeats
            p = np.asarray(pts, float)
            n = np.cross(p[1] - p[0], p[-1] - p[0])
            size = np.linalg.norm(n)
            if size < 0.05 or not own and abs(n[2]) > 0.5 * size:        # skylights stay dark
                continue
            c = _chance(p.mean(0))
            if c > (1.0 if curtain or own else SHOPS if shop else HOMES):
                continue
            name = "n_" + mat if own else "n_shop" if shop else "n_curtain" if curtain else f"n_win{int(c / HOMES * 7.99) % 4}"
            _put(sink, name, p, n / size, uv, 0.03)
            if name.startswith("n_win") or own:
                lit.append((name, p, n / size, uv))


def upstairs(sink, lit: list) -> None:
    """Lit windows on the painted walls of upper floors, whose material name says where the windows are (`facades._bay`)."""
    for (mat, _), faces in list(sink.faces.items()):
        if not mat.startswith("b_l_"):
            continue
        sash, wide, sill, head = mat.split("-")[-4:]
        half, top, bottom = int(wide) / 200, 1 - int(head) / 100, 1 - int(sill) / 100
        for pts, uv in faces:
            p, t = np.asarray(pts, float), np.asarray(uv, float)
            n, k = np.cross(p[1] - p[0], p[-1] - p[0]), np.array((t[1] - t[0], t[-1] - t[0]))
            size = np.linalg.norm(n)
            if size < 0.05 or abs(np.linalg.det(k)) < 1e-6:
                continue
            step = np.linalg.solve(k, np.array((p[1] - p[0], p[-1] - p[0])))       # metres in the world for one bay and one storey
            (i0, j0), (i1, j1) = np.round(t.min(0)).astype(int), np.round(t.max(0)).astype(int)
            for i in range(i0, i1):
                for j in range(j0, j1):
                    mid = p[0] + (np.array((i + 0.5, j + 0.5)) - t[0]) @ step
                    c = _chance(mid)
                    if c > FLATS:
                        continue
                    box = np.array(((i + 0.5 - half, j + bottom), (i + 0.5 + half, j + bottom), (i + 0.5 + half, j + top), (i + 0.5 - half, j + top)))
                    corners = p[0] + (box - t[0]) @ step
                    q = facades.cell("b_win_white", int(c / FLATS * 97) % 4, int(sash))
                    quad = ((q[0], q[3]), (q[2], q[3]), (q[2], q[1]), (q[0], q[1]))
                    name = f"n_win{int(c / FLATS * 7.99) % 4}"
                    _put(sink, name, corners, n / size, quad, 0.03)
                    lit.append((name, corners, n / size, quad))


def distant(sink, lit: list) -> None:
    """The same lit windows for the simple houses of the distance, and their shops."""
    for name, p, n, uv in lit:
        _put(sink, name, p, n, uv, 0.30)
    windows(sink, [])


def _put(sink, name, p, n, uv, off):
    sink.face(name, [tuple(q) for q in p + n * off], uv)


def texture(name: str) -> np.ndarray:
    """Pictures of what one sees behind lit glass; frames are dark."""
    r = facades.rng_for(name)
    if name.startswith("n_b_"):
        return facades.texture(name[2:])
    if name == "n_shop":
        return np.clip(facades.texture("b_shop").astype(float) * (1.5, 1.35, 1.1), 0, 255).astype(np.uint8)
    if name == "n_curtain":                                  # offices: a third of the panes, same grid as facades._curtain
        img = np.zeros((512, 512, 3))
        for j in range(8):
            busy = r.uniform(0.1, 0.65)                      # some floors have gone home
            for i in range(16):
                if r.random() < busy:
                    img[j * 64 + 4:j * 64 + 50, i * 32 + 2:i * 32 + 30] = np.asarray((236, 226, 196)) * np.linspace(1.0, 0.55, 46)[:, None, None] * r.uniform(0.6, 1)
        return img.astype(np.uint8)
    lamp = np.asarray(WARM[int(name[-1])], float)

    def pane(kind, row):
        y, x = np.mgrid[0:128, 0:128] / 128
        light = 0.45 + 0.55 * np.exp(-((x - 0.5) ** 2 + (y - 0.25) ** 2) / 0.18)
        behind = lamp * light[..., None]
        return facades._window(facades.SASHES[row], kind, (10, 9, 8), r, behind=behind)
    return np.clip(facades._grid("b_win_white", 128, 128, pane), 0, 255).astype(np.uint8)


def paint(meshes) -> None:
    """Full light for lit pictures. Runs after `look.shade`, which paints everything as if outside."""
    for mb in meshes:
        for (mat, _), items in (mb.parts.items() if mb is not None else ()):
            if mat.startswith("n_"):
                for k, (pos, uv, nrm, _, tris) in enumerate(items):
                    items[k] = (pos, uv, nrm, np.ones((len(pos), 4)), tris)
