"""Wild ground and trees from satellite measurements instead of dice.

`raster.canopy` tells how high the greenery is on every square metre, `raster.cover` what the ground is made of in 10 m
squares. Both are looked up once per map; without them (no network, sea, clouds) the older rules in `props` do the planting.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import climate, raster
from .world import _blur

BUILT, TREES, SHRUBS, GRASS, CROPS, BARE, SNOW, WET, MANGROVE, MOSS = 50, 10, 20, 30, 40, 60, 70, 90, 95, 100
ARID = ("desert", "colddesert", "steppe")
HOME = 26.0                  # ground this close to a house belongs to it
MANAGED = {"pitch", "golf_course", "fairway", "green", "tee", "cemetery", "grave_yard", "garden", "flowerbed", "playground", "village_green", "grass", "track"}


def fill(w, cache: Path) -> None:
    """Set `w.canopy` and `w.landcover`, None where they cannot be had."""
    w.canopy = w.landcover = None
    for name, read in (("canopy", raster.canopy), ("landcover", raster.cover)):
        try:
            setattr(w, name, read(w, cache))
        except (OSError, ValueError) as error:               # nice to have, never a reason to fail
            print(f"no {name}:", error)


def _cells(mask, xs, ys, step):
    """Smooth outline of the marked cells of a grid."""
    boxes = []
    for i in range(mask.shape[0]):
        row = np.concatenate(([0], mask[i].astype(np.int8), [0]))
        a, b = np.flatnonzero(np.diff(row) == 1), np.flatnonzero(np.diff(row) == -1)
        if len(a):
            boxes.append(shapely.box(xs[a] - step / 2, ys[i] - step / 2, xs[b - 1] + step / 2, ys[i] + step / 2))
    if not boxes:
        return Polygon()
    g = shapely.union_all(np.concatenate(boxes))
    r = step * 0.8
    g = g.buffer(-r, quad_segs=2).buffer(2 * r, quad_segs=2).buffer(-r, quad_segs=2).simplify(0.7)
    parts = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area > 60]) for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 80]
    return shapely.union_all(parts) if parts else Polygon()


def wild(w, step=5.0) -> dict[str, Polygon]:
    """Natural ground by material, away from houses: what covers the land that nobody mapped."""
    if getattr(w, "landcover", None) is None:
        return {}
    c = climate.of(w)
    xs, ys = np.arange(-w.half_w + step / 2, w.half_w, step), np.arange(-w.half_h + step / 2, w.half_h, step)
    x, y = np.meshgrid(xs, ys)
    # the squares of the satellite would show, so their borders are bent
    dx = 4 * np.sin(y / 9.0 + 1.7 * np.sin(x / 17.0)) + 2 * np.sin(y / 4.1)
    dy = 4 * np.sin(x / 8.0 + 1.9 * np.sin(y / 15.0)) + 2 * np.sin(x / 3.7)
    kind = w.landcover.value(x + dx, y + dy)
    near = np.zeros(x.shape, bool)
    homes = [b.poly for b in w.buildings]
    if homes:
        near.ravel()[np.unique(shapely.STRtree(homes).query(shapely.points(x.ravel(), y.ravel()), predicate="dwithin", distance=HOME)[0])] = True
    arid = c.group in ARID
    out = {k: np.zeros(x.shape, bool) for k in ("snow", "rock", "marsh", "moss", "field", "gravel", "desert", "forest", "scrub", "meadow", "dirt")}
    away = ~near
    out["snow"] = (kind == SNOW) & away
    out["marsh"] = np.isin(kind, (WET, MANGROVE)) & away
    out["moss"] = (kind == MOSS) & away
    out["field"] = (kind == CROPS) & away
    slope = np.hypot(*np.gradient(w.sample(w.land if w.land is not None else w.dem, x, y), step))
    bare = (kind == BARE) & away
    out["rock"] = bare & (slope > 0.55)
    out["desert" if arid else "gravel" if c.group in ("tundra", "ice", "taiga") or slope.mean() > 0.2 else "dirt"] |= bare & (slope <= 0.55)
    out["scrub"] |= (kind == SHRUBS) & away
    out["scrub" if arid or c.group in ("dry", "savanna", "prairie") else "meadow"] |= (kind == GRASS) & away
    if getattr(w, "canopy", None) is not None:
        green = _blur((w.canopy.value(x, y) > 3).astype(float), 1.6)
        out["forest"] = (green > 0.62) & away
        for k in ("meadow", "scrub", "dirt", "gravel"):
            out[k] &= ~out["forest"]
    else:
        out["forest"] = (kind == TREES) & away
    return {k: g for k, m in out.items() if m.any() and not (g := _cells(m, xs, ys, step)).is_empty}


def floor_of_yards(w) -> str:
    """What lies around houses where nobody waters a lawn."""
    c = climate.of(w)
    if c.group in ("desert", "colddesert"):
        return "desert"
    return {"tundra": "gravel", "ice": "gravel", "steppe": "dirt", "savanna": "dirt"}.get(c.group, "grass")


# ---------------------------------------------------------------- trees

LOW, TALL = 2.6, 3.2         # greenery between them is a big bush; above it is a tree


def crowns(w, budget: int, known=()) -> np.ndarray:
    """(x, y, height) of trees that together make up the measured canopy.

    A tall point becomes a tree that takes the canopy around it, then the next one that is left. `known` are trees
    (x, y, height) that are placed already. If there are more than `budget`, trees stand further apart rather than leaving holes."""
    xs, ys = np.arange(-w.half_w + 0.5, w.half_w), np.arange(-w.half_h + 0.5, w.half_h)
    x, y = np.meshgrid(xs, ys)
    h = w.canopy.smooth(x, y)
    h = np.where(h < LOW * 0.8, 0, h)
    rank = _blur(h, 2.0).ravel()                             # the middle of a crown comes before its rim
    apart = 1.0
    for _ in range(6):
        out = _cover(h.copy(), rank, xs[0], ys[0], apart, known)
        if len(out) <= budget:
            break
        apart *= max(1.12, math.sqrt(len(out) / max(budget, 1)) * 1.03)
    return out[np.argsort(-out[:, 2], kind="stable")[:budget]]


def _cover(h, rank, x0, y0, apart, known):
    ny, nx = h.shape
    discs: dict[int, tuple] = {}

    def take(i, j, top):
        s = max(1, round(apart * (1.6 + 0.4 * top)))
        if s not in discs:
            r = np.arange(-2 * s, 2 * s + 1)
            discs[s] = np.hypot(*np.meshgrid(r, r))
        a, b, c, d = max(i - 2 * s, 0), min(i + 2 * s + 1, ny), max(j - 2 * s, 0), min(j + 2 * s + 1, nx)
        far = discs[s][a - i + 2 * s:b - i + 2 * s, c - j + 2 * s:d - j + 2 * s]
        spot = h[a:b, c:d]
        spot[(far <= s) | (spot < 0.7 * top)] = 0            # what is much lower beside it is the rim of its crown

    for x, y, top in known:
        i, j = int(round(y - y0)), int(round(x - x0))
        if 0 <= i < ny and 0 <= j < nx:
            take(i, j, max(top, 5.0))
    out, flat = [], h.ravel()
    spots = np.flatnonzero(flat)
    for k in spots[np.argsort(-rank[spots], kind="stable")].tolist():
        top = flat[k]
        if top > 0:
            i, j = divmod(k, nx)
            out.append((x0 + j, y0 + i, float(top)))
            take(i, j, top)
    return np.array(out).reshape(-1, 3)


def fit(models, names, height: float, dice: float) -> tuple[str, float]:
    """A model whose usual size is near the wanted height, and its scale."""
    good = [n for n in names if 0.62 <= height / models[n].height <= 1.4] or [min(names, key=lambda n: abs(math.log(height / models[n].height)))]
    n = good[int(dice * len(good)) % len(good)]
    return n, float(np.clip(height / models[n].height, 0.45, 1.6))


def plant(w, p, rng, models, budget: int) -> int:
    """Put the measured trees and big bushes into a `props.Placer`. Returns how many found a place."""
    c = climate.of(w)
    known = [(i[1], i[2], models[i[0]].height * i[4]) for i in p.items if models[i[0]].kind == "tree"]
    trees = crowns(w, budget, known)
    if not len(trees):
        return 0
    forest = shapely.union_all([w.layers[k] for k in ("forest",) if k in w.layers])
    walks = w.layers.get("sidewalk", Polygon())
    hard = shapely.union_all([w.layers[k] for k in ("sidewalk", "drive", "concrete") if k in w.layers])
    parks = [a.poly for a in w.areas if a.cls in ("park", "garden", "cemetery", "grave_yard", "village_green", "recreation_ground")]
    parks = shapely.union_all(parks) if parks else Polygon()
    for g in (forest, walks, hard, parks):
        shapely.prepare(g)
    xy, top = trees[:, :2] + rng.uniform(-0.6, 0.6, (len(trees), 2)), trees[:, 2]
    inside = lambda g, q: shapely.contains_xy(g, q[..., 0], q[..., 1])
    use = np.where(inside(forest, xy), "forest", np.where(inside(parks, xy), "park", np.where(shapely.dwithin(shapely.points(xy), walks, 2.5), "street", "yard")))
    # a crown that hangs over a roof or a street has its trunk beside it
    ring = np.array([(0.0, 0.0)] + [(r * math.cos(t), r * math.sin(t)) for r, n in ((1.2, 6), (2.4, 8), (3.8, 10), (5.4, 12)) for t in np.arange(n) * 2 * math.pi / n + r])
    spots = xy[:, None] + ring[None]
    ok = p.clear(spots.reshape(-1, 2), wall=1.3, road=0.5).reshape(len(xy), -1)
    cost = np.hypot(*ring.T)[None] + 2.6 * inside(hard, spots) + np.where(ok, 0, 1e6)
    cost[:, 1:] += np.where(np.hypot(*ring[1:].T)[None] > 1.6 + 0.24 * top[:, None], 1e6, 0)
    best = cost.argmin(1)
    ground = w.surface(*xy.T) - w.z_shift
    pal = {}
    dice, count = rng.random((3, len(xy))), 0
    for k in range(len(xy)):
        if cost[k, best[k]] > 1e5:
            continue
        band = int(ground[k] // 150)
        names = pal.setdefault(band, climate.palette(c, band * 150.0 + 75))
        bush = top[k] < TALL
        real = 1.15 * top[k] + 0.5                           # the measurement misses the tips
        if bush:
            name, scale = fit(models, [n for n in names["bush"] + names["under"] if models[n].height >= 1] or names["bush"], real * 0.8, dice[0, k])
        else:
            name, scale = fit(models, names[use[k]], real, dice[0, k])
        x, y = spots[k, best[k]]
        count += p.add(name, float(x), float(y), dice[1, k] * 6.283, scale, room=1.2 if bush else 1.8)
    return count
