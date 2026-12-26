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

from . import climate, drylands, raster, satellite
from .world import _blur

BUILT, TREES, SHRUBS, GRASS, CROPS, BARE, SNOW, WET, MANGROVE, MOSS = 50, 10, 20, 30, 40, 60, 70, 90, 95, 100
ARID = ("desert", "colddesert", "steppe")
HOME = 26.0                  # ground this close to a house belongs to it
KEPT = {"school", "college", "university", "education", "kindergarten", "hospital", "clinic", "park", "recreation_ground", "residential", "retail", "commercial", "religious", "place_of_worship",
        "cemetery", "grave_yard", "golf_course", "stadium", "sports_centre", "playground", "pitch", "track", "village_green", "garden"}       # mown where grass grows by itself
MANAGED = {"pitch", "golf_course", "fairway", "green", "tee", "cemetery", "grave_yard", "garden", "flowerbed", "playground", "village_green", "grass", "track"}


def fill(w, cache: Path) -> None:
    """Set `w.canopy` and `w.landcover`, None where they cannot be had."""
    w.canopy = w.landcover = None
    for name, read in (("canopy", raster.canopy), ("landcover", raster.cover)):
        try:
            setattr(w, name, read(w, cache))
        except (OSError, ValueError) as error:               # nice to have, never a reason to fail
            print(f"no {name}:", error)
    w.tones = {}
    if drylands.community(climate.at(w.lat0, w.lon0)) is not None:          # open ground is most of the view there
        try:
            w.tones = satellite.tones(w, cache)
            if climate.at(w.lat0, w.lon0).group == "savanna":              # green, golden or burnt black, as the season has it
                w.tones.pop("low", None)
        except (OSError, ValueError, raster.Missing) as error:
            print("no satellite picture:", error)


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
    xs, ys = np.arange(w.x0 + step / 2, w.x1, step), np.arange(w.y0 + step / 2, w.y1, step)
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
    xs, ys = np.arange(w.x0 + 0.5, w.x1), np.arange(w.y0 + 0.5, w.y1)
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
        if not bush and ground[k] > 1.15 * c.tree_line:      # a boulder or a roof
            continue
        if not p.roomy(name, x, y, scale):
            name, scale = fit(models, [n for n in names[use[k]] + names["street"] if p.roomy(n, x, y)], real, dice[0, k])
        count += p.add(name, float(x), float(y), dice[1, k] * 6.283, scale, room=1.2 if bush else 1.8)
    return count


# ---------------------------------------------------------------- stones, stumps and cacti

BOULDERS = ["prop_rock_1_a", "prop_rock_1_b", "prop_rock_1_c", "prop_rock_4_big2"]
STONES = ["prop_rock_1_d", "prop_rock_1_e", "prop_rock_1_f", "prop_rock_4_a", "prop_rock_4_c", "prop_rock_4_big", "prop_rock_5_a", "prop_rock_5_c"]
WOOD = ["prop_tree_fallen_01", "prop_tree_fallen_02", "prop_tree_stump_01"]


def litter(w, p, rng, most=1600) -> int:
    """What lies around in wild country, by the kind of ground."""
    c, count = climate.of(w), 0
    low = climate.palette(c)["under"]
    rules = (("rock", 13.0, 0.35, BOULDERS + STONES), ("gravel", 15.0, 0.25, STONES + BOULDERS[2:3]), ("moss", 15.0, 0.25, STONES), ("snow", 40.0, 0.25, BOULDERS),
             ("scrub", 11.0, 0.35, low * 3 + STONES), ("desert", 14.0, 0.33, low * 3 + STONES), ("forest", 24.0, 0.2, WOOD))
    if drylands.community(c) is not None:                    # there `drylands` has put down plants and stones
        rules = [r for r in rules if r[0] in ("rock", "forest", "snow", "moss")]
    spots = []
    for name, step, share, models in rules:
        area = w.layers.get(name)
        if area is None or area.is_empty or area.area < 400:
            continue
        shapely.prepare(area)
        xs, ys = np.arange(w.x0, w.x1, step), np.arange(w.y0, w.y1, step)
        q = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        q = q + rng.random(q.shape) * step
        # stones come in groups
        dense = share * (1 + np.sin(q[:, 0] / 31 + 2 * np.sin(q[:, 1] / 47)) * np.sin(q[:, 1] / 37))
        q = q[(rng.random(len(q)) < dense) & shapely.contains_xy(area, q[:, 0], q[:, 1])]
        q = q[p.clear(q, wall=6.0, road=2.5)]
        spots += [(models[int(a * len(models))], *xy, t * 6.283, 0.7 + 0.6 * s) for xy, (a, t, s) in zip(q.tolist(), rng.random((len(q), 3)).tolist())]
    for i in rng.permutation(len(spots))[:most]:
        model, x, y, turn, scale = spots[i]
        count += p.add(model, x, y, turn, scale, room=2.2)
    return count


# ---------------------------------------------------------------- trees far away

NEEDLES = ("cedar", "pine", "cypress", "snow_tree")


def _fir(rng):
    """A conifer from afar: ragged skirts of branches above each other. Vertices for a height of 1, triangles, normals."""
    v, t, wide = [], [], rng.uniform(0.85, 1.2)
    for low, r, top in ((0.07, 0.17, 0.46), (0.26, 0.145, 0.64), (0.45, 0.11, 0.82), (0.63, 0.075, 1.0)):
        a = np.arange(7) * 2 * np.pi / 7 + rng.uniform(0, 6)
        out = r * wide * np.where(np.arange(7) % 2, 0.62, 1.0) * rng.uniform(0.75, 1.2, 7)
        n = len(v)
        v += [(c * q, s * q, low + z) for c, s, q, z in zip(np.cos(a), np.sin(a), out, 0.05 * (out < 0.8 * r) + rng.uniform(-0.025, 0.025, 7))] + [(*rng.uniform(-0.008, 0.008, 2), top)]
        t += [(n + i, n + (i + 1) % 7, n + 7) for i in range(7)]
    v = np.array(v)
    way = v * (1, 1, 0)
    return v, np.array(t), way / np.maximum(np.hypot(*way.T[:2])[:, None], 0.02) * (1, 1, 0) + (0, 0, 0.45)


def _both(v, t, n):
    """Faces for both sides, for leaves without thickness."""
    return np.concatenate((v, v)), np.concatenate((t, t[:, ::-1] + len(v))), np.concatenate((n, n))


def _join(parts):
    at = np.cumsum([0] + [len(v) for v, _, _ in parts])
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + k for p, k in zip(parts, at)]), np.concatenate([p[2] for p in parts])


def _lump(rng, centre, wide, high, sides=5):
    """A dented ball of leaves."""
    rows, a = ((-0.9, 0.35), (-0.25, 1.0), (0.45, 0.85)), np.arange(sides) * 2 * np.pi / sides
    v = [(math.cos(k + rng.uniform(-0.25, 0.25)) * r * f, math.sin(k + rng.uniform(-0.25, 0.25)) * r * f, z + rng.uniform(-0.16, 0.16))
         for z, r in rows for k, f in zip(a, rng.uniform(0.75, 1.25, sides))] + [(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0)]
    v = np.array(v) * (wide, wide, high)
    t = [q for row in (0, sides) for i in range(sides) for q in ((row + i, row + (i + 1) % sides, row + sides + i),
                                                                 (row + (i + 1) % sides, row + sides + (i + 1) % sides, row + sides + i))]
    t += [(2 * sides + i, 2 * sides + (i + 1) % sides, 3 * sides) for i in range(sides)]
    n = v / (wide, wide, high)
    return v + centre, np.array(t), n


def _crown(rng):
    """A broad-leaved tree from afar: some lumps of leaves beside and above each other, with twigs sticking out."""
    turn, parts = rng.uniform(0, 6), [_lump(rng, (0, 0, 0.7), 0.27, 0.3)]
    for k in range(2):
        a = turn + k * math.pi + rng.uniform(-0.6, 0.6)
        parts.append(_lump(rng, (math.cos(a) * 0.2, math.sin(a) * 0.2, rng.uniform(0.46, 0.6)), rng.uniform(0.2, 0.27), rng.uniform(0.17, 0.23)))
    a, up = rng.uniform(0, 2 * np.pi, 9), rng.uniform(-0.3, 1.2, 9)
    way = np.column_stack((np.cos(a) * np.cos(up), np.sin(a) * np.cos(up), np.sin(up)))
    base, side = np.array((0, 0, 0.62)) + way * (0.27, 0.27, 0.24), np.column_stack((-np.sin(a), np.cos(a), np.zeros(9))) * 0.07
    v = np.stack((base - side, base + side + (0, 0, 0.03), base + way * rng.uniform(0.09, 0.17, (9, 1)) + rng.uniform(-0.03, 0.03, (9, 3))), 1)
    parts.append(_both(v.reshape(-1, 3), np.arange(27).reshape(9, 3), np.repeat(way, 3, 0)))
    return _join(parts)


def _palm(rng, wide=0.42, sag=0.2):
    """A bare trunk and a tuft of hanging leaves."""
    lean, top = rng.uniform(-0.05, 0.05, 2), 0.86
    a = np.arange(3) * 2 * np.pi / 3
    ring = np.column_stack((np.cos(a), np.sin(a), np.zeros(3)))
    trunk = (np.concatenate((ring * 0.022, ring * 0.015 + (*lean, top))), np.array([q for i in range(3) for q in ((i, (i + 1) % 3, i + 3), ((i + 1) % 3, (i + 1) % 3 + 3, i + 3))]),
             np.concatenate((ring, ring)))
    a = np.arange(9) * 2 * np.pi / 9 + rng.uniform(-0.25, 0.25, 9)
    rise, far = rng.uniform(-0.05, 0.14, 9), wide * rng.uniform(0.8, 1.15, 9)
    out, side = np.column_stack((np.cos(a), np.sin(a), np.zeros(9))), np.column_stack((-np.sin(a), np.cos(a), np.zeros(9))) * wide * 0.17
    start = np.tile((*lean, top), (9, 1))
    middle = start + out * far[:, None] * 0.55 + np.column_stack((np.zeros((9, 2)), rise + 0.03))
    tip = start + out * far[:, None] + np.column_stack((np.zeros((9, 2)), rise - sag))
    v = np.stack((start, middle - side, middle + side, tip), 1).reshape(-1, 3)
    t = np.array([q for i in range(0, 36, 4) for q in ((i, i + 1, i + 2), (i + 1, i + 3, i + 2))])
    return _join([trunk, _both(v, t, np.repeat(out * 0.5 + (0, 0, 0.8), 4, 0))])


def _shrub(rng):
    v, t, n = _lump(rng, (0, 0, 0.45), 0.8, 0.55)
    return v, t, n * (1, 1, 0.8) + (0, 0, 0.3)


def _cactus(rng):
    """A column with two arms."""
    def post(x, y, low, high, r):
        a = np.arange(4) * np.pi / 2
        ring = np.column_stack((np.cos(a), np.sin(a), np.zeros(4)))
        return (np.concatenate((ring * r + (x, y, low), ring * r * 0.8 + (x, y, high))), np.array([q for i in range(4) for q in ((i, (i + 1) % 4, i + 4), ((i + 1) % 4, (i + 1) % 4 + 4, i + 4))]
                                                                                             + [(4, 5, 6), (4, 6, 7)]), np.concatenate((ring, ring + (0, 0, 0.5))))
    a = rng.uniform(0, 6)
    c, s = math.cos(a) * 0.15, math.sin(a) * 0.15
    return _join([post(0, 0, 0, 1, 0.045), post(c, s, rng.uniform(0.35, 0.5), rng.uniform(0.65, 0.9), 0.035), post(-c, -s, rng.uniform(0.3, 0.45), rng.uniform(0.55, 0.8), 0.035)])


SHAPES = {"fir": ("y_needles", _fir), "snowy": ("y_snowy", _fir), "crown": ("y_leaves", _crown), "palm": ("y_leaves", _palm),
          "fan": ("y_leaves", lambda rng: _palm(rng, 0.17, 0.1)), "shrub": ("y_shrub", _shrub), "cactus": ("y_needles", _cactus)}


def _shape(kind: str, model: str) -> str | None:
    """Which simple shape stands for a model beyond the distance at which the game stops drawing it."""
    if kind == "bush":
        return "shrub" if "creosote" in model else "cactus" if "cactus_01" in model else None
    if kind != "tree" or "dead" in model:
        return None
    return ("snowy" if "snow" in model else "fan" if "palm_fan" in model else "palm" if "palm" in model
            else "fir" if any(k in model for k in NEEDLES) else "crown")


def far_trees(w, tiles) -> list:
    """Simple crowns for each tile. The game stops drawing its own trees at about 200 m, which would leave mountains bald."""
    from .mesh import MeshBuilder
    out = [MeshBuilder() for _ in tiles]
    trees = [(x, y, h * s, yaw, _shape(kind, m)) for kind, m, x, y, yaw, s, h in getattr(w, "placed", ()) if _shape(kind, m)]
    if not trees:
        return out
    shapes = {k: [make(np.random.default_rng(n)) for n in range(5)] for k, (_, make) in SHAPES.items()}
    xy = np.array([t[:2] for t in trees])
    z = w.surface(xy[:, 0], xy[:, 1])
    hit = shapely.STRtree(tiles).query(shapely.points(xy), predicate="intersects")
    tile = np.full(len(xy), -1)
    tile[hit[0]] = hit[1]
    kinds = np.array([t[4] for t in trees])
    kind_of = np.arange(len(xy)) * 7 % 5
    for k in np.unique(tile[tile >= 0]):
        for shape, one in ((k, n) for k in shapes for n in range(5)):
            m = np.flatnonzero((tile == k) & (kinds == shape) & (kind_of == one))
            if not len(m):
                continue
            v, t, n = shapes[shape][one]
            high, turn = np.array([trees[i][2] for i in m]), np.array([trees[i][3] for i in m])
            c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
            spin = lambda q: np.stack((q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, np.broadcast_to(q[:, 2], (len(m), len(q)))), -1)
            pos = spin(v) * high[:, None, None] + np.column_stack((xy[m], z[m]))[:, None]
            round_ = np.arctan2(v[:, 1], v[:, 0]) / 3
            uv = np.dstack((round_ + turn[:, None], -v[None, :, 2] * high[:, None] / 5))
            tris = (t[None] + np.arange(len(m))[:, None, None] * len(v)).reshape(-1, 3)
            out[k].add(SHAPES[shape][0], pos.reshape(-1, 3), uv.reshape(-1, 2), tris, normals=spin(n).reshape(-1, 3), color=(0.8, 0.02, 0.47, 1.0), collide=None)
    return out
