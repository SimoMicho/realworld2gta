"""What grows in dry country: a plant community for every dry region, dense where the satellite sees plants, empty where it does not.

Numbers are plants per hectare of closed scrub, rounded from the usual descriptions of these landscapes. The big ones are placed one by one
(`plant`), the small ones go into the grass batches (`small`, used by grass.py). Models stand for the nearest relative the game has."""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely

from . import climate

CREOSOTE, SAGUARO = ["prop_creosote_b_01"], ["prop_cactus_01e"]
CACTI, PRICKLY = ["prop_cactus_01a", "prop_cactus_01b", "prop_cactus_01c", "prop_cactus_01d"], ["prop_cactus_02", "prop_cactus_03"]
AGAVE, DEAD = ["prop_agave_01", "prop_agave_02", "prop_aloevera_01"], ["prop_bush_dead_02"]
THORN, SHRUB = ["prop_tree_mquite_01"], ["prop_bush_med_05", "prop_bush_med_06"]
STONE = ["prop_rock_1_d", "prop_rock_1_e", "prop_rock_1_f", "prop_rock_4_a", "prop_rock_4_c", "prop_rock_4_big", "prop_rock_3_b", "prop_rock_3_c", "prop_rock_3_d"]
LAYERS = ("scrub", "desert", "dirt", "gravel", "rock", "meadow")

BRITTLE, SAGE, BIGSAGE, BRUSH = "proc_brittlebush_01", "proc_desert_sage_01", "proc_sage_01", "proc_indian_pbrush_01"
LOW, DRYPLANT, LEAFY, LUPIN, LIZARD = "proc_scrub_bush01", "proc_dry_plants_01", "proc_leafybush_01", "proc_lupins_01", "proc_lizardtail_01"
STRAW, STRAW2, PEBBLE = "proc_drygrasses01", "proc_drygrasses01b", ["proc_stones_02", "proc_stones_03", "proc_stones_04", "proc_stones_05"]


@dataclasses.dataclass(frozen=True)
class Community:
    name: str
    big: tuple = ()          # (models, plants per hectare, smallest and largest scale)
    small: tuple = ()        # (model, plants per hectare)
    straw: float = 500.0     # tufts of dry grass per hectare
    stones: float = 10.0


SONORA = Community("Sonoran desert", ((CREOSOTE, 110, 0.7, 1.35), (THORN + ["prop_desert_iron_01"], 16, 0.6, 1.15), (SAGUARO, 10, 0.55, 1.6), (CACTI, 7, 0.4, 0.9),
                   (PRICKLY, 26, 0.7, 1.3), (AGAVE, 8, 0.7, 1.2), (DEAD, 6, 0.4, 0.8)), ((BRITTLE, 200), (LOW, 160), (DRYPLANT, 50)), 260)
MOJAVE = Community("Mojave desert", ((CREOSOTE, 120, 0.6, 1.2), (climate.JOSHUA, 14, 0.7, 1.3), (PRICKLY, 12, 0.6, 1.1), (DEAD, 6, 0.4, 0.7)), ((LOW, 220), (SAGE, 160)), 220)
CHIHUAHUA = Community("Chihuahuan desert", ((CREOSOTE, 130, 0.6, 1.2), (THORN, 9, 0.5, 0.9), (PRICKLY, 24, 0.7, 1.3), (AGAVE, 45, 0.7, 1.3)), ((LOW, 160), (DRYPLANT, 60)), 600)
SAGEBRUSH = Community("sagebrush steppe", ((SHRUB, 40, 0.6, 1.0), (DEAD, 5, 0.3, 0.6)), ((BIGSAGE, 420), (SAGE, 380), (BRUSH, 20)), 700)
CAATINGA = Community("thorn scrub of the American tropics", ((CREOSOTE + SHRUB, 90, 0.8, 1.4), (THORN, 30, 0.6, 1.1), (CACTI, 12, 0.6, 1.2), (PRICKLY, 20, 0.7, 1.3)), ((LOW, 200), (LIZARD, 40)), 400)
PUNA = Community("Atacama and Altiplano", ((SHRUB, 25, 0.4, 0.8), (CACTI[:2], 1.5, 0.5, 1.0)), ((LOW, 260), (SAGE, 100)), 700, 22)
PATAGONIA = Community("Patagonian steppe", ((SHRUB, 60, 0.4, 0.8),), ((LOW, 320), (BIGSAGE, 120)), 1200, 12)
OUTBACK = Community("Australian outback", ((THORN, 22, 0.6, 1.2), (["prop_tree_eucalip_01"], 2.5, 0.45, 0.8), (SHRUB + CREOSOTE, 45, 0.7, 1.3), (DEAD, 7, 0.4, 0.9)), ((LOW, 160), (SAGE, 80)), 2200, 5)
KALAHARI = Community("Kalahari and Karoo", ((THORN, 7, 0.7, 1.3), (SHRUB + CREOSOTE, 70, 0.6, 1.2), (AGAVE[2:], 9, 0.7, 1.2), (DEAD, 5, 0.4, 0.8)), ((LOW, 200), (SAGE, 160)), 1300, 7)
SAHARA = Community("Sahara and Arabia", ((SHRUB + CREOSOTE, 28, 0.5, 1.0), (THORN, 2.5, 0.6, 1.3), (DEAD, 9, 0.3, 0.7)), ((LOW, 120), (SAGE, 50)), 260, 14)
SAHEL = Community("Sahel", ((THORN, 16, 0.7, 1.4), (SHRUB + CREOSOTE, 55, 0.6, 1.2), (DEAD, 5, 0.4, 0.8)), ((LOW, 90), (DRYPLANT, 40)), 2000, 3)
THAR = Community("Thar desert", ((THORN, 18, 0.5, 1.1), (SHRUB + CREOSOTE, 70, 0.6, 1.2), (DEAD, 5, 0.4, 0.8)), ((LOW, 130), (DRYPLANT, 50)), 700, 5)
CENTRAL_ASIA = Community("deserts of Central Asia", ((SHRUB + DEAD, 45, 0.5, 1.0), (CREOSOTE, 25, 0.6, 1.3)), ((SAGE, 380), (LOW, 160)), 900, 9)
MAQUIS = Community("Mediterranean scrub", ((SHRUB + CREOSOTE, 170, 0.7, 1.3), (["prop_tree_olive_01"], 7, 0.4, 0.8), (AGAVE, 4, 0.8, 1.2)), ((LEAFY, 160), (LOW, 220), (LUPIN, 30)), 900, 12)
CHAPARRAL = Community("chaparral", ((SHRUB + CREOSOTE, 190, 0.8, 1.4), (["prop_tree_oak_01"], 1.5, 0.35, 0.6)), ((BIGSAGE, 200), (LEAFY, 120), (BRUSH, 40)), 900, 8)
SAVANNA = Community("savanna", ((THORN, 9, 0.8, 1.6), (SHRUB, 30, 0.7, 1.3)), ((LEAFY, 40), (LOW, 60)), 3600, 2)


def community(c) -> Community | None:
    """The plants of a dry place, None where forests or meadows are the natural cover."""
    lat, lon, g = c.lat, c.lon, c.group
    if c.winter or g not in ("desert", "colddesert", "steppe", "prairie", "dry", "savanna"):
        return None
    if g == "savanna":                                       # elsewhere that climate means monsoon forest and rice
        return SAVANNA if -20 < lon < 52 else None
    if lon < -30:
        if lat > 14.5:
            if g == "dry":
                return CHAPARRAL if lat < 42 else None
            if 33.7 < lat < 37.6 and -118.9 < lon < -113.3:
                return MOJAVE
            if 22 < lat <= 34.9 and -117 < lon < -109.3:
                return SONORA
            if g in ("prairie", "colddesert"):
                return SAGEBRUSH if lon < -103 and lat > 35 else CHIHUAHUA if lat < 35 else None      # the Great Plains are grass
            return CHIHUAHUA if lat > 21 else CAATINGA
        if lat < -38 and g != "dry":
            return PATAGONIA
        return PUNA if g in ("desert", "colddesert") else CHAPARRAL if g == "dry" else CAATINGA
    if lat < -10 and lon > 110:
        return MAQUIS if g == "dry" else OUTBACK
    if lat < -12 and g != "dry":
        return KALAHARI
    if g == "dry":
        return MAQUIS
    if lat > 35 and lon < 45:                                # inland Spain, Anatolia
        return MAQUIS if lon < 25 else CENTRAL_ASIA
    if 61 < lon < 90 and lat < 33:
        return THAR
    if lon > 45 and lat > 33:
        return CENTRAL_ASIA
    return SAHEL if g == "steppe" and lat < 20 else SAHARA


def _classes(w, q):
    return w.landcover.value(q[:, 0], q[:, 1]) if getattr(w, "landcover", None) is not None else np.full(len(q), 20)


def life(w) -> float:
    """0 where the open land is nothing but sand and stone, 1 where plants are everywhere."""
    if getattr(w, "landcover", None) is None:
        return 0.6
    x, y = np.meshgrid(np.arange(-w.half_w + 5, w.half_w, 10.0), np.arange(-w.half_h + 5, w.half_h, 10.0))
    kind = w.landcover.value(x, y)
    green, bare = np.isin(kind, (10, 20, 30, 90)).sum(), (kind == 60).sum()
    return float(np.clip(2.2 * green / max(green + bare, 1), 0.012, 1))


def _share(kind, alive, bare, grass):
    """How much of the full number grows on each kind of land cover."""
    return np.select([kind == 20, kind == 30, kind == 60, kind == 50, kind == 10, kind == 90], [1.0, grass, bare * alive, 0.4 * alive, 0.7, 0.4], 0.0)


def _ground(w, *names):
    parts = [w.layers[k] for k in names if k in w.layers and not w.layers[k].is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def _throw(w, rng, area, number: float, share) -> np.ndarray:
    """`number` points a hectare inside an area, thinned by `share(points)` and gathered in loose groups."""
    x0, y0, x1, y1 = area.bounds
    n = rng.poisson(number * 1.6 * (x1 - x0) * (y1 - y0) / 1e4)
    q = np.column_stack((rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)))
    wave = 1 + 0.6 * np.sin(q[:, 0] / 21 + 2 * np.sin(q[:, 1] / 33)) * np.sin(q[:, 1] / 27 + 1.5 * np.sin(q[:, 0] / 39))
    q = q[rng.random(n) < wave * share(q) / 1.6]
    return q[shapely.contains_xy(area, q[:, 0], q[:, 1])] if len(q) else q


def plant(w, p, rng, most: int) -> int:
    """Shrubs, small trees, cacti and stones of the region, into a `props.Placer`."""
    kind = community(climate.of(w))
    area = _ground(w, *LAYERS)
    if kind is None or area.is_empty:
        return 0
    shapely.prepare(area)
    alive, spots = life(w), []
    grows = lambda q: _share(_classes(w, q), alive, 0.55, 0.45)
    lies = lambda q: np.where(_classes(w, q) == 60, 1.0, 0.35) * (0.15 if alive < 0.05 else 1.0)       # dunes carry no stones
    for models, number, low, high, share in [(*b, grows) for b in kind.big] + [(STONE, kind.stones, 0.4, 1.1, lies)]:
        q = _throw(w, rng, area, number, share)
        q = q[p.clear(q, wall=2.5, road=1.6)]
        spots += [(models[int(a * len(models))], x, y, t * 6.283, low + (high - low) * s ** 1.5) for (x, y), (a, t, s) in zip(q.tolist(), rng.random((len(q), 3)).tolist())]
    count = 0
    for i in rng.permutation(len(spots))[:max(most, 0)]:     # a large map gets them thinner, never a bare corner
        count += p.add(*spots[i], room=1.3)
    return count


def small(w, rng, thin: float = 1.0) -> dict[str, np.ndarray]:
    """Low plants, dry grass and pebbles by model, for the grass batches."""
    kind = community(climate.of(w))
    area = _ground(w, *LAYERS)
    if kind is None or area.is_empty:
        return {}
    area = area.buffer(-0.4, quad_segs=1)
    if area.is_empty:
        return {}
    shapely.prepare(area)
    alive, out = life(w), {}
    for model, number in kind.small:
        out[model] = _throw(w, rng, area, number * thin, lambda q: _share(_classes(w, q), alive, 0.55, 0.5))
    for model in (STRAW, STRAW2):
        out[model] = _throw(w, rng, area, kind.straw / 2 * thin, lambda q: _share(_classes(w, q), alive, 0.35, 1.25))
    if alive > 0.05:
        for model in PEBBLE:
            out[model] = _throw(w, rng, area, 12 * kind.stones ** 0.5 * thin, lambda q: np.where(_classes(w, q) == 60, 1.0, 0.4))
    return {k: q for k, q in out.items() if len(q)}
