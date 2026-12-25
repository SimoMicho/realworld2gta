"""Files for the 3D preview in the app: one vertex and index buffer grouped by texture, and the textures as images."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import nature

MAX_TRIANGLES = 2_500_000       # beyond this the distant version of the buildings is shown
GREEN, DARK, SNOWY, METAL = "_leaves", "_needles", "_snowy", "_metal"
COLOURS = {GREEN: (74, 104, 48), DARK: (44, 72, 44), SNOWY: (206, 214, 218), METAL: (86, 88, 90)}


def _solid(sections):
    """Closed shape from stacked hexagons: (height, radius) from bottom to top."""
    a = np.arange(6) * np.pi / 3
    v = np.concatenate([np.column_stack((r * np.cos(a), r * np.sin(a), np.full(6, z))) for z, r in sections])
    t = []
    for low in range(0, 6 * len(sections) - 6, 6):
        for i in range(6):
            p, q = low + i, low + (i + 1) % 6
            t += [(p, q, p + 6), (q, q + 6, p + 6)]
    return v, np.array(t)


ROUND = _solid([(0, .025), (.3, .025), (.32, .2), (.55, .32), (.8, .24), (1, .02)])
CONE = _solid([(0, .02), (.12, .02), (.13, .2), (1, .005)])
POLE = _solid([(0, .015), (1, .01)])
SHAPES: dict = {}               # palms, shrubs and cacti as nature.far_trees draws them


def _placed(w):
    """Simple stand-ins for the game's own trees and lamp posts."""
    groups: dict[str, list] = {}
    for kind, model, x, y, yaw, scale, height in getattr(w, "placed", ()):
        shape = nature._shape(kind, model)
        if shape in ("palm", "fan", "shrub", "cactus"):
            groups.setdefault(DARK if shape == "cactus" else GREEN, []).append((SHAPES.setdefault(shape, nature.SHAPES[shape][1](np.random.default_rng(1))[:2]), x, y, height * scale))
        elif kind in ("tree", "bush"):
            conifer = any(k in model for k in ("cedar", "pine", "cypress", "snow"))
            groups.setdefault(SNOWY if "snow" in model else DARK if conifer else GREEN, []).append((CONE if conifer else ROUND, x, y, height * scale))
        elif kind in ("light", "signal", "pole"):
            groups.setdefault(METAL, []).append((POLE, x, y, height))
    for mat, items in groups.items():
        z = w.surface([i[1] for i in items], [i[2] for i in items])
        pos, tris, n = [], [], 0
        for ((v, t), x, y, h), z0 in zip(items, z):
            pos.append(v * h + (x, y, z0))
            tris.append(t + n)
            n += len(v)
        pos = np.concatenate(pos)
        yield mat, pos, np.zeros((len(pos), 2)), np.concatenate(tris)


def write(w, assets, images: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    near = sum(a.mesh.triangle_count for a in assets) < MAX_TRIANGLES
    groups: dict[str, list] = {}
    for a in assets:
        for mat, _, pos, uv, _, col, tris in (a.mesh if near or a.far is None else a.far).merged():
            if mat != "x_solid" and not mat.startswith("n_"):        # collision, and light of the night
                groups.setdefault(mat, []).append((np.column_stack((pos, col[:, 0])), uv, tris))
    for mat, *part in _placed(w):
        groups.setdefault(mat, []).append((np.column_stack((part[0], np.full(len(part[0]), 0.8))), *part[1:]))
    draws, vertices, indices, nv, ni = [], [], [], 0, 0
    for mat, parts in sorted(groups.items(), key=lambda g: (g[0].startswith("d_"), g[0])):      # see-through ones last
        first = ni
        for pos, uv, tris in parts:
            vertices.append(np.concatenate((pos, uv), 1).astype("<f4"))
            indices.append((tris + nv).astype("<u4"))
            nv, ni = nv + len(pos), ni + tris.size
        draws.append({"texture": mat, "first": first, "count": ni - first})
        image = np.full((4, 4, 3), COLOURS[mat], np.uint8) if mat in COLOURS else np.asarray(images[mat])
        Image.fromarray(image.astype(np.uint8)).save(out / f"{mat}.png", compress_level=1)
    (out / "scene.bin").write_bytes(b"".join(v.tobytes() for v in vertices) + b"".join(i.tobytes() for i in indices))
    (out / "scene.json").write_text(json.dumps({"floats": 6, "vertices": nv, "indices": ni, "draws": draws, "half": [w.half_w, w.half_h]}))
