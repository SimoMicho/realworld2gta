"""Real blades of grass: batches of the game's own grass models on every lawn, laid out as in its own files.

Measured on the game's `*_grass_0.ymap` files: under 1024 plants per batch, about 0.8 plants per square metre of lawn,
drawn up to 50 m away, tinted with the colour of the ground below, sizes in `ScaleRange` steps of 1/255.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import shapely
from fivefury import Vector3, Ymap
from fivefury.ymap.grass import Aabb, GrassInstance

from . import climate, drylands
from .traffic import cover

# model: (share of the plants, size range, drawn up to, fades from)
LAWN = {"urbangrngrass_01": (0.86, (0.6, 1.2, 0.3), 50, 15.0), "urbangrnfrnds_01": (0.09, (0.5, 1.0, 0.3), 30, 12.0),
        "proc_grassdandelion01": (0.05, (0.6, 0.9, 0.2), 35, 15.0)}
MOST_PLANTS = {"performance": 150_000, "balanced": 350_000, "high": 600_000}
WILD = {"proc_grasses01": (0.55, (0.4, 0.8, 0.2), 100, 18.0), "urbanweeds01": (0.2, (0.5, 1.2, 0.3), 45, 15.0),
        "proc_grassfronds01": (0.25, (0.4, 0.8, 0.2), 30, 12.0)}
# what nobody mows stands to the knees and closer together
TALL = {"proc_grasses01": (0.74, (0.65, 1.15, 0.2), 100, 24.0), "proc_grassfronds01": (0.16, (0.5, 0.95, 0.2), 40, 15.0), "urbanweeds01": (0.10, (0.6, 1.3, 0.3), 45, 15.0)}
# low plants of dry country: size range, drawn up to, fades from
SCRUB = {**{n: (1.0, (0.6, 1.25, 0.3), 100, 60.0) for n in (drylands.BRITTLE, drylands.SAGE, drylands.BIGSAGE, drylands.BRUSH, drylands.LOW, drylands.DRYPLANT,
                                                            drylands.LEAFY, drylands.LUPIN, drylands.LIZARD)},
         **{n: (1.0, (0.45, 1.0, 0.3), 40, 22.0) for n in (drylands.STRAW, drylands.STRAW2)}, **{n: (1.0, (0.6, 1.6, 0.3), 40, 22.0) for n in drylands.PEBBLE}}
DRY = {"proc_grasses01": (0.5, (0.3, 0.7, 0.2), 80, 18.0), "urbanweeds01": (0.5, (0.4, 0.9, 0.3), 45, 15.0)}
STEP = {"performance": 1.6, "balanced": 1.15, "high": 0.95}      # metres between plants
CELL, TILE = 160.0, 32.0        # size of a file and of a batch
BLOCK_CELL = 320.0            # size of a file in the blocks of a large map
MOST = 1000                     # plants in a batch
TINT = (98, 105, 76)            # average of the game's own lawns


def _spots(w, area, step, rng):
    """Jittered grid points inside an area."""
    x0, y0, x1, y1 = area.bounds
    xs, ys = np.arange(x0, x1, step), np.arange(y0, y1, step)
    out = []
    shapely.prepare(area)
    for part in np.array_split(xs, max(1, len(xs) * len(ys) // 200000)):
        q = np.stack(np.meshgrid(part, ys), -1).reshape(-1, 2)
        q = q + rng.random(q.shape) * step
        out.append(q[shapely.contains_xy(area, q[:, 0], q[:, 1])])
    return np.concatenate(out) if out else np.zeros((0, 2))


def plant(w, surface):
    """(rules, model, xy, z, normal, size 0-1, tone) groups of all plants, for the files and for tests."""
    rng = np.random.default_rng(zlib.crc32((f"{w.lat0:.5f},{w.lon0:.5f} grass" + ("" if w.core is w.extent else f" {w.x0:.0f} {w.y0:.0f}")).encode()))
    step, out = STEP.get(w.options.name, 1.15), []
    kinds = ((LAWN, "grass", step), (WILD, "forest", step * 1.5), (TALL, "meadow", step * 0.9), (DRY, "scrub", step * 2.2), (DRY, "moss", step * 3.0),
             (WILD, "marsh", step * 1.3))
    if climate.of(w).winter:                                 # snow lies on it
        return []
    if drylands.community(climate.of(w)) is not None:        # its own plants instead of green weeds
        kinds = tuple(k for k in kinds if k[1] != "scrub")
        found = drylands.small(w, rng)
        most = MOST_PLANTS.get(w.options.name, 350_000) * w.options.share / 2
        few = min(1.0, most / max(sum(map(len, found.values())), 1))
        for model, q in found.items():
            q = q[(rng.random(len(q)) < few) & w.mine(q[:, 0], q[:, 1])]
            z = surface(q[:, 0], q[:, 1])
            dx, dy = (surface(q[:, 0] + a, q[:, 1] + b) - z for a, b in ((0.4, 0), (0, 0.4)))
            n = np.column_stack((-dx / 0.4, -dy / 0.4, np.ones(len(q))))
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            k = np.maximum(np.abs(dx), np.abs(dy)) < 0.4
            if k.any():
                out.append((SCRUB, model, q[k], z[k], n[k], rng.random(k.sum()), 1 + rng.normal(0, 0.07, k.sum())))
    own = lambda layer: cover(w, layer) if w.core is w.extent else cover(w, layer).intersection(w.core)
    total = sum(own(layer).area / apart ** 2 for _, layer, apart in kinds)
    thin = max(1.0, math.sqrt(total / (MOST_PLANTS.get(w.options.name, 350_000) * w.options.share)))        # whole valleys of meadow get fewer blades
    for names, layer, apart in kinds:
        apart = apart * (thin if layer != "grass" else min(thin, 1.5))
        area = own(layer).buffer(-0.22, quad_segs=1)    # blades lean over the edge as it is
        pitches = [a.poly for a in w.areas if a.cls == "pitch"]
        if pitches:                                          # mown short, and the lines stay visible
            area = area.difference(shapely.union_all(pitches))
        if area.is_empty:
            continue
        q = _spots(w, area, apart, rng)
        if not len(q):
            continue
        z = surface(q[:, 0], q[:, 1])
        dx, dy = (surface(q[:, 0] + a, q[:, 1] + b) - z for a, b in ((0.3, 0), (0, 0.3)))
        flat = np.maximum(np.abs(dx), np.abs(dy)) < 0.25     # not on kerbs and walls
        n = np.column_stack((-dx / 0.3, -dy / 0.3, np.ones(len(q))))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        pick, size = rng.random(len(q)), np.clip(rng.normal(0.55, 0.22, len(q)), 0.05, 1.0)
        # patches of longer, darker and drier grass, tens of metres wide
        wave = np.sin(q[:, 0] / 11 + 2 * np.sin(q[:, 1] / 23)) * np.sin(q[:, 1] / 13 + 2 * np.sin(q[:, 0] / 19))
        size, tone = np.clip(size + 0.15 * wave, 0, 1), 1 + 0.07 * wave + rng.normal(0, 0.06, len(q))
        at = 0.0
        for model, (share, *_) in names.items():
            k = flat & (pick >= at) & (pick < at + share)
            at += share
            if k.any():
                out.append((names, model, q[k], z[k], n[k], size[k], tone[k]))
    return out


def build(w, surface, origin, name: str) -> dict[str, bytes]:
    """Files `<name>_grass_XX.ymap`."""
    groups, cells = plant(w, surface), {}
    x0, y0, x1, _ = w.core.bounds
    side = BLOCK_CELL if x1 - x0 < w.x1 - w.x0 else CELL     # the game has room for 10,020 .ymap in all, large maps have to save
    c = climate.of(w)
    tint = np.array(TINT) * (np.array(c.look[0]) / climate.BASE["grass"])          # yellower where summers are dry
    for rule, model, q, z, n, size, tone in groups:
        key = np.floor((q - (x0, y0)) / TILE).astype(int)
        order = np.lexsort((key[:, 1], key[:, 0]))
        cut = np.flatnonzero(np.any(np.diff(key[order], axis=0) != 0, axis=1)) + 1
        for k in np.split(order, cut):
            for part in np.array_split(k, math.ceil(len(k) / MOST)):
                cells.setdefault(tuple((key[k[0]] * TILE // side).astype(int)), []).append(
                    (rule[model], model, np.column_stack((q[part], z[part])) + origin, n[part], size[part], tone[part]))
    files = {}
    for i, (_, batches) in enumerate(sorted(cells.items())):
        m, lo, hi, reach = Ymap(name=f"{name}_grass_{i:02d}"), [], [], 0
        for (_, scale, lod, fade), model, p, n, size, tone in batches:
            a, b = p.min(0) - 0.01, p.max(0) + 0.01
            colour = np.clip(np.array(tint)[None] * tone[:, None], 0, 255).astype(int).tolist()
            m.grass_batch(batch_aabb=Aabb(Vector3(*a.tolist()), Vector3(*b.tolist())), scale_range=Vector3(*scale), archetype_name=model,
                          lod_dist=lod, lod_fade_start_dist=fade, lod_inst_fade_range=0.75, orient_to_terrain=1.0,
                          instances=[GrassInstance(Vector3(*x), Vector3(*y), tuple(c), s, 235)
                                     for x, y, c, s in zip(p.tolist(), n.tolist(), colour, (size * 255).astype(int).tolist())])
            lo.append(a), hi.append(b + (0, 0, 1.5))
            reach = max(reach, lod)
        lo, hi = np.min(lo, 0), np.max(hi, 0)
        m.entities_extents_min, m.entities_extents_max = Vector3(*lo.tolist()), Vector3(*hi.tolist())
        m.streaming_extents_min, m.streaming_extents_max = Vector3(*(lo - reach).tolist()), Vector3(*(hi + reach).tolist())
        files[f"{m.name}.ymap"] = m.to_bytes()
    return files
