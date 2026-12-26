"""What makes surfaces look solid: baked ambient light, relief maps and shine.

Vertex colours are light in this game, not paint: red is how much sky light a point gets, green how much light of
interiors. Its own buildings have red around 0.4 near the ground and in corners, 0.9 in the open, and green near zero;
with everything at 1 a map looks like cut paper. Blue is near one half there.
"""
from __future__ import annotations

import numpy as np
import shapely
from PIL import Image

from . import facades
from .textures import mipmaps  # noqa: F401  (same chain for all maps)

INDOOR, BLUE = 0.06, 0.47
UNDER = 0.18                 # indoor light for the underside of bridges
GROUND_RELIEF = {"track": 2.4, "track_wood": 2.4, "y_fence": 1.8, "y_hedge": 3.0, "road": 1.3, "lot": 1.3, "parking": 1.0, "zebra": 0.8, "sidewalk": 1.6, "drive": 1.4, "concrete": 1.4, "paving": 2.2,
                 "cobble": 3.0, "gravel": 3.0, "rock": 3.0, "wall": 2.4, "bridge": 1.2, "curb": 1.0, "grass": 1.6, "forest": 2.2,
                 "dirt": 1.8, "snow": 0.7, "meadow": 2.4, "scrub": 2.0, "field": 2.6, "marsh": 2.0, "moss": 2.4, "desert": 1.4, "sand": 1.2, "seabed": 1.2, "bark": 3.0, "planks": 2.0, "pool": 0.8}
WALL_RELIEF = {"brick": 2.2, "siding": 2.6, "shake": 2.4, "batten": 2.4, "stucco": 1.6, "ashlar": 2.2, "rubble": 2.8, "panel": 1.4,
               "ribbed": 2.4, "shingle": 2.4, "slate": 2.4, "tile": 3.0, "seam": 2.4, "flat": 1.0, "gravel": 2.4}
MATTE = dict(bumpiness=1.0, specularIntensityMult=0.08, specularFalloffMult=30.0, specularFresnel=0.75)
GLASS = dict(specularIntensityMult=1.0, specularFalloffMult=400.0, specularFresnel=0.9)


def relief_of(name: str) -> float:
    """Strength of a material's relief, 0 for flat ones."""
    if name.startswith("b_"):
        return WALL_RELIEF.get(facades.pattern(name), 0.0) if name[2:4] in ("w_", "r_") else 0.0
    return GROUND_RELIEF.get(name, 0.0)


def shiny(name: str) -> bool:
    return name.startswith(("b_win", "b_shop", "b_door")) or name.startswith("b_") and facades.pattern(name) == "curtain"


CALM = {"ashlar", "brick", "rubble", "paving", "cobble", "panel"}       # laid stones: their joints matter, not their stains


def normal_map(img: np.ndarray, strength: float, calm: bool = False) -> np.ndarray:
    """Relief from a picture whose joints and gaps are darker than its stones. Green points up the picture, as in the game."""
    h = img.astype(float) @ (0.3, 0.59, 0.11) / 255
    h = (h * 2 + np.roll(h, 1, 0) + np.roll(h, -1, 0) + np.roll(h, 1, 1) + np.roll(h, -1, 1)) / 6
    if calm:                                                   # flat faces with a trace of grain, cut by the dark joints
        face = np.percentile(h, 35)
        h = np.minimum(h, face) + 0.12 * np.maximum(h - face, 0)
    k = strength * img.shape[1] / 256 * 1.6
    x, y = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * k, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    top = np.hypot(x, y)
    squash = np.where(top > 1e-9, np.tanh(top) / np.maximum(top, 1e-9), 1.0)       # no needle-sharp edges
    n = np.dstack((x * squash, y * squash, np.ones_like(x)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip(np.round(n * 127.5 + 127.5), 0, 255).astype(np.uint8)


def shine_map(img: np.ndarray) -> np.ndarray:
    """White where a picture of a window or door shows glass, which is darker than frames and curtains."""
    lum = img.astype(float) @ (0.3, 0.59, 0.11)
    mask = np.clip((125 - lum) / 45, 0.05, 1.0) * 255
    return np.repeat(mask[..., None], 3, 2).astype(np.uint8)


def extra_maps(images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`<name>_n` and `<name>_s` pictures for all materials that use them."""
    out = {}
    for name, img in images.items():
        img = np.asarray(img)[..., :3]
        if relief_of(name):
            n = normal_map(img, relief_of(name), (facades.pattern(name) if name.startswith("b_") else name) in CALM)
            if img.shape[0] > 512:
                n = np.asarray(Image.fromarray(n).resize((512, 512), Image.BOX))
            out[f"{name}_n"] = n
        elif shiny(name):
            out[f"{name}_s"] = shine_map(img)
    return out


def tangents(pos, uv, normals, tris) -> np.ndarray:
    """Direction of u per vertex, and the side of -v as w (measured: that is how the game's files do it)."""
    p, t = pos[tris], uv[tris]
    d1, d2, a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    s = np.where(det < 0, -1.0, 1.0)[:, None]
    du, dv = (d1 * b[:, 1:] - d2 * a[:, 1:]) * s, (d2 * a[:, :1] - d1 * b[:, :1]) * s
    tu, tv = np.zeros_like(pos), np.zeros_like(pos)
    for i in range(3):
        np.add.at(tu, tris[:, i], du)
        np.add.at(tv, tris[:, i], dv)
    tu -= normals * (tu * normals).sum(1, keepdims=True)
    ln = np.linalg.norm(tu, axis=1, keepdims=True)
    spare = np.cross(normals, np.where(np.abs(normals[:, 2:]) < 0.9, (0.0, 0, 1), (0.0, 1, 0)))
    tu = np.where(ln > 1e-9, tu / np.maximum(ln, 1e-9), spare / np.maximum(np.linalg.norm(spare, axis=1, keepdims=True), 1e-9))
    side = np.where((np.cross(normals, tu) * tv).sum(1) > 0, -1.0, 1.0)
    return np.column_stack((tu, side))


# ---------------------------------------------------------------- baked sky light

def shade(w, ground, near, far) -> None:
    """Set the vertex colours of all meshes: dark at the foot of walls, under eaves and in narrow streets."""
    feet = np.array([b.poly for b in w.buildings if b.min_height < 3.0], object)
    tree = shapely.STRtree(feet) if len(feet) else None

    def distance(xy, reach):
        out = np.full(len(xy), reach)
        if tree is not None and len(xy):
            (i, _), d = tree.query_nearest(shapely.points(xy), max_distance=reach, return_distance=True, all_matches=False)
            out[i] = d
        return out

    def paint(mb, light, bridges=False):
        for key, items in mb.parts.items():
            if bridges and key[0] == "bridge":               # the light a deck gets back from the ground, or it is black from below
                for k, (pos, uv, nrm, col, tris) in enumerate(items):
                    lamp = np.where(nrm[:, 2] < -0.2, UNDER, INDOOR)
                    items[k] = (pos, uv, nrm, np.column_stack((np.ones(len(pos)), lamp, np.full(len(pos), BLUE), np.ones(len(pos)))), tris)
                continue
            for k, (pos, uv, nrm, col, tris) in enumerate(items):
                sky = np.clip(light(pos, nrm), 0.0, 1.0)
                mb.parts[key][k] = (pos, uv, nrm, np.column_stack((sky, np.full(len(pos), INDOOR), np.full(len(pos), BLUE), np.ones(len(pos)))), tris)

    def on_ground(pos, nrm):
        d = distance(pos[:, :2], 14.0)
        return (0.95 - 0.38 * np.exp(-d / 1.1) - 0.14 * np.exp(-d / 6.0)) * np.where(nrm[:, 2] < 0.35, 0.72, 1.0)

    def on_building(pos, nrm):
        up = pos[:, 2] - w.height(pos[:, 0], pos[:, 1])
        wall = 0.44 + 0.3 * np.clip(up / 9.0, 0, 1) ** 0.7
        out = np.where(nrm[:, 2] > 0.35, np.clip(0.62 + up / 24, 0.62, 0.92), wall)
        return np.where(nrm[:, 2] < -0.35, 0.3, out)

    for mb in ground:
        paint(mb, on_ground, True)
    for mb in (*near, *far):
        if mb is not None:
            paint(mb, on_building)


def foot_lines(w, wide=1.3):
    """Rings around buildings, so that the ground has points where the shade of the walls ends."""
    solid = [b.poly for b in w.buildings if b.min_height < 3.0]
    return shapely.union_all(solid).buffer(wide, join_style="mitre", mitre_limit=1.5).simplify(0.15) if solid else None
