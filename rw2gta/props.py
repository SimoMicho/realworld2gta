"""Vegetation, street furniture and parked cars, placed with the game's own models (.ymap).

Every model name is in the public object list of the base game (DurtyFree/gta-v-data-dumps,
ObjectList.ini); all but ten of the trees were also seen in Rockstar's own placement files
(patchday27ng). Which way a model faces was measured on those: a light's arm and the front
of a bench, bin or sign point along the model's -Y axis.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import shapely

from fivefury import CarGen, Quaternion, Vector3, Ymap, YmapEntityFlags, YmapLodLevel, jenk_hash

from . import junctions
from . import climate, drylands, nature
from .traffic import cover
from .world import STREETS


@dataclasses.dataclass(frozen=True)
class Model:
    kind: str
    lod: float          # metres; -1 = distance stored with the model
    height: float       # approximate, for placement decisions only
    dynamic: bool       # can be knocked over or pushed


TREE, SHRUB = ("tree", 220.0), ("bush", 80.0)
MODELS: dict[str, Model] = {
    **{n: Model(*TREE, h, False) for n, h in {
        "prop_tree_eng_oak_01": 14, "prop_tree_oak_01": 13, "prop_tree_maple_02": 9, "prop_tree_maple_03": 7,
        "prop_tree_birch_01": 9, "prop_tree_birch_02": 9, "prop_tree_birch_03": 6, "prop_tree_birch_03b": 6,
        "prop_tree_birch_04": 11, "prop_tree_cedar_02": 20, "prop_tree_cedar_03": 20, "prop_tree_cedar_04": 18,
        "prop_tree_cedar_s_01": 9, "prop_tree_cedar_s_04": 8, "prop_tree_cedar_s_05": 5, "prop_tree_cedar_s_06": 6,
        "prop_tree_pine_01": 16, "prop_tree_pine_02": 14, "prop_w_r_cedar_01": 18, "prop_tree_cypress_01": 9,
        "prop_tree_eucalip_01": 16, "prop_tree_jacada_01": 9, "prop_tree_lficus_02": 9, "prop_tree_lficus_03": 8,
        "prop_tree_lficus_05": 6, "prop_tree_lficus_06": 7, "prop_tree_olive_01": 7, "prop_tree_mquite_01": 5,
        "prop_palm_fan_03_b": 9, "prop_palm_fan_03_c": 12, "prop_palm_fan_03_d": 16, "prop_palm_huge_01a": 24,
        "prop_palm_med_01b": 7, "prop_palm_sm_01a": 5, "prop_palm_sm_01f": 5}.items()},
    **{n: Model(*SHRUB, h, False) for n, h in {
        "prop_bush_lrg_01b": 3, "prop_bush_lrg_02b": 3, "prop_bush_med_01": 1.5, "prop_bush_med_02": 1.5,
        "prop_bush_med_03": 1.2, "prop_bush_med_05": 1.2, "prop_bush_med_06": 1.2, "prop_bush_neat_05": 1,
        "prop_bush_neat_06": 1, "prop_bush_neat_08": 1, "prop_plant_fern_01b": 0.8, "prop_plant_fern_02b": 0.8,
        "prop_agave_01": 0.8, "prop_plant_palm_01a": 1.5, "prop_bush_dead_02": 2.5, "prop_snow_bush_01_a": 1.6, "prop_snow_bush_03": 3.3, "prop_snow_bush_04": 1.8,
        "prop_agave_02": 1.4, "prop_aloevera_01": 1.0, "prop_cactus_02": 1.1, "prop_cactus_03": 1.4}.items()},
    # low country can be seen far across, so these are drawn as far as trees
    **{n: Model("bush", 215.0, h, False) for n, h in {
        "prop_creosote_b_01": 1.6, "prop_cactus_01a": 4.3, "prop_cactus_01b": 4.6, "prop_cactus_01c": 4.1, "prop_cactus_01d": 4.8, "prop_cactus_01e": 6.5}.items()},
    **{n: Model(*TREE, h, False) for n, h in {
        "prop_joshua_tree_01a": 3.7, "prop_joshua_tree_01b": 4.0, "prop_joshua_tree_01c": 4.7, "prop_joshua_tree_01d": 4.9, "prop_joshua_tree_01e": 4.4,
        "prop_joshua_tree_02a": 4.8, "prop_joshua_tree_02b": 5.3, "prop_joshua_tree_02d": 6.0, "prop_desert_iron_01": 4.7, "prop_tree_birch_05": 4.5,
        "prop_snow_tree_03_e": 6.5, "prop_snow_tree_03_h": 11.3, "prop_snow_tree_03_i": 17.9, "prop_s_pine_dead_01": 11.9}.items()},
    **{n: Model("rock", 160.0, h, False) for n, h in {
        "prop_rock_1_a": 3.1, "prop_rock_1_b": 3.4, "prop_rock_1_c": 3.1, "prop_rock_1_d": 1.5, "prop_rock_1_e": 1.7, "prop_rock_1_f": 1.4,
        "prop_rock_3_a": 2.2, "prop_rock_3_b": 1.1, "prop_rock_3_c": 1.1, "prop_rock_3_d": 1.1, "prop_rock_4_a": 1.0, "prop_rock_4_c": 0.8, "prop_rock_4_big": 1.4, "prop_rock_4_big2": 2.1, "prop_rock_5_a": 0.4, "prop_rock_5_c": 0.4}.items()},
    **{n: Model("wood", 90.0, h, False) for n, h in {"prop_tree_fallen_01": 1.4, "prop_tree_fallen_02": 1.4, "prop_tree_stump_01": 1.7}.items()},
    **{n: Model("yard", 60.0, h, True) for n, h in {
        "prop_bbq_1": 1.4, "prop_bbq_5": 1.7, "prop_patio_lounger1": 0.9, "prop_table_03": 0.8, "prop_table_04": 0.8, "prop_chair_01a": 0.95, "prop_chair_08": 1.0,
        "prop_parasol_01": 3.0, "prop_woodpile_01a": 1.0, "prop_logpile_01": 1.8, "prop_wheelbarrow01a": 0.6}.items()},
    "prop_streetlight_01": Model("light", -1.0, 9.0, True),
    "prop_streetlight_03": Model("light", -1.0, 9.0, True),
    "prop_traffic_01a": Model("signal", -1.0, 8.0, True),
    "prop_traffic_01d": Model("signal", -1.0, 8.0, True),
    "prop_sign_road_01a": Model("stop", -1.0, 2.6, True),
    "prop_fire_hydrant_1": Model("hydrant", -1.0, 0.9, True),
    "prop_bench_01a": Model("bench", -1.0, 0.9, True),
    "prop_bin_05a": Model("bin", -1.0, 1.0, True),
    "prop_bin_08a": Model("bin", -1.0, 1.0, True),
    "prop_postbox_01a": Model("postbox", -1.0, 1.4, True),
    "prop_news_disp_02a": Model("news", -1.0, 1.1, True),
    "prop_busstop_02": Model("busstop", -1.0, 2.8, False),
    "prop_telegraph_01b": Model("pole", 150.0, 11.0, False),
    **{f"prop_gas_pump_1{k}": Model("pump", -1.0, 1.9, True) for k in "abcd"},
    "prop_elecbox_05a": Model("elecbox", -1.0, 1.3, False),
    "prop_bollard_02a": Model("bollard", -1.0, 1.0, False),
    "prop_dumpster_01a": Model("dumpster", -1.0, 1.4, True),
    "prop_picnictable_02": Model("table", -1.0, 0.8, True),
}
# half the width of thick trunks at the ground, metres; estimated from pictures out of the game, all others are slim
TRUNK = {"prop_tree_eng_oak_01": 1.7, "prop_tree_oak_01": 0.8, "prop_tree_eucalip_01": 0.7, "prop_tree_lficus_02": 0.7, "prop_tree_cedar_02": 0.6,
         "prop_tree_cedar_03": 0.6, "prop_tree_cedar_04": 0.6, "prop_w_r_cedar_01": 0.6}
LIFT = {"prop_table_03": 0.4, "prop_table_04": 0.4, "prop_chair_08": 0.52}       # models whose origin is in their middle
REACH = 150.0            # streaming distance assumed for models that bring their own
CELL = 300.0
MODULE = 16.6             # an aisle with bays on both sides, as painted by the parking texture
BAY = MODULE / 6
VANILLA_FLAGS = 1572864  # set on practically every entity of the game's own files
LOW_PRIORITY = 2
CAR_FLAGS = 3680         # the most common value: day and night, both game modes
FRONT = -math.pi / 2     # direction of the model's front in its own frame
SIDEWALK = 2.2
FOREST = {"forest", "wood", "scrub", "shrub", "orchard"}
PARK = {"park", "garden", "cemetery", "grave_yard", "village_green", "recreation_ground", "playground"}
OPEN = {"pitch", "farmland", "beach", "sand", "golf_course", "wetland", "meadow", "track", "runway", "construction"}


@dataclasses.dataclass
class Bays:
    geom: shapely.Polygon
    origin: np.ndarray
    angle: float


class Placer:
    """Accepts placements that stay clear of roads, buildings and each other."""

    def __init__(self, w):
        self.w = w
        self.road = cover(w, "road", "parking", "drive")
        solid = [b.poly for b in w.buildings] + list(getattr(w, "obstacles", ()))
        self.walls = shapely.STRtree(solid) if solid else None
        lines = [f[0] for f in getattr(w, "fences", ())]
        self.fences = shapely.STRtree(lines) if lines else None
        self.edge = shapely.get_parts(self.road.segmentize(20.0).boundary)
        self.edge = shapely.STRtree(np.concatenate([_pieces(e) for e in self.edge])) if len(self.edge) else None
        self.area = w.extent.buffer(-1.5).difference(w.water.buffer(0.8, quad_segs=2))
        self.treeless = climate.of(w).treeless
        self.hard = cover(w, "road", "parking", "drive", "sidewalk", "concrete")
        kerbs = [_pieces(r) for part in shapely.get_parts(self.hard) if part.geom_type == "Polygon" for r in (part.exterior, *part.interiors)]
        self.kerbs = shapely.STRtree(np.concatenate(kerbs)) if kerbs else None
        shapely.prepare(self.hard)
        if "rail" in w.layers:                               # nothing stands or hangs over a track
            self.area = self.area.difference(w.layers["rail"].buffer(1.2, quad_segs=2))
        play = [a.poly for a in w.areas if a.cls in ("pitch", "playground")] + [v.outline for v in getattr(w, "venues", ())]
        if play:                                             # nothing stands on a sports field but its own goals
            self.area = self.area.difference(shapely.union_all(play).buffer(1.0, quad_segs=2))
        decks = [d.outline.buffer(1.5) for d in getattr(getattr(w, "strata", None), "decks", ())]
        if decks:                                            # crowns and lamps would come up through a bridge
            self.area = self.area.difference(shapely.union_all(decks))
        doors = getattr(w, "doors", ())
        self.doors = shapely.STRtree(shapely.linestrings(np.array(doors))) if len(doors) else None
        self.turns = shapely.STRtree(w.turns) if getattr(w, "turns", None) else None         # nothing solid where cars cut a corner
        shapely.prepare(self.road)
        shapely.prepare(self.area)
        self.items: list[tuple[str, float, float, float, float]] = []   # model, x, y, yaw, scale
        self.grid: dict[tuple[int, int], list[tuple[float, float, float, str]]] = {}

    def clear(self, xy, wall=0.4, road=0.3):
        """Which points lie on dry land inside the map, off the road and away from walls."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0, bool)
        pts = shapely.points(xy)
        ok = shapely.contains_xy(self.area, xy[:, 0], xy[:, 1]) & ~shapely.contains_xy(self.road, xy[:, 0], xy[:, 1])
        for tree, gap in ((self.walls, wall), (self.edge, road), (self.fences, 0.45), (self.doors, 1.1), (self.turns, 0.1)):
            if tree is not None:
                ok[tree.query(pts, predicate="dwithin", distance=gap)[0]] = False
        return ok

    def roomy(self, model, x, y, scale=1.0) -> bool:
        """Whether a thick trunk keeps off pavements, drives and walls. Slim ones may stand in a pavement."""
        r, p = TRUNK.get(model, 0.0) * scale, shapely.Point(x, y)
        if r < 0.5:
            return True
        return not (self.hard.contains(p) or any(t is not None and len(t.query(p, predicate="dwithin", distance=r + 0.5)) for t in (self.kerbs, self.walls, self.fences)))

    def add(self, model, x, y, yaw=0.0, scale=1.0, room=0.6, same=0.0):
        """Place a model unless something is within `room` or one of its kind within `same` metres."""
        kind, reach = MODELS[model].kind, max(room, same, 1.0)
        if kind == "tree" and (self.treeless or not self.roomy(model, x, y, scale)):
            return False
        n = int(reach // 10) + 1
        cx, cy = int(x // 10), int(y // 10)
        for i in range(cx - n, cx + n + 1):
            for j in range(cy - n, cy + n + 1):
                for px, py, r, k in self.grid.get((i, j), ()):
                    if math.hypot(px - x, py - y) < max(room, r, same if k == kind else 0.0):
                        return False
        self.grid.setdefault((cx, cy), []).append((x, y, min(room, 2.0), kind))
        self.items.append((model, x, y, yaw, scale))
        return True


def _pieces(ring):
    c = shapely.get_coordinates(ring)
    return shapely.linestrings(np.stack((c[:-1], c[1:]), 1))


def _along(line, step, offset):
    """Points every `step` metres on both sides of a line with the direction towards the road."""
    d = np.diff(line, axis=0)
    ln = np.hypot(d[:, 0], d[:, 1])
    keep = ln > 1e-6
    a, d, ln = line[:-1][keep], d[keep], ln[keep]
    if not len(ln):
        return np.zeros((0, 2)), np.zeros(0)
    start = np.concatenate(([0.0], np.cumsum(ln)))
    s = np.arange(step / 2, start[-1], step)
    i = np.clip(np.searchsorted(start, s, "right") - 1, 0, len(ln) - 1)
    t = d[i] / ln[i][:, None]
    p, nrm = a[i] + t * (s - start[i])[:, None], np.column_stack((-t[:, 1], t[:, 0]))
    xy = np.stack((p + nrm * offset, p - nrm * offset), 1).reshape(-1, 2)
    to = np.stack((-nrm, nrm), 1).reshape(-1, 2)
    return xy, np.arctan2(to[:, 1], to[:, 0])


NARROW = 2.2                 # a sidewalk needs this width before anything stands on it


def _aside(p, walks, xy, to):
    """Points on narrow sidewalks moved behind them. Returns the points and which of them block a sidewalk nevertheless."""
    if not len(xy):
        return xy, np.zeros(0, bool)
    d = np.arange(-12, 13) * 0.2
    out = -np.column_stack((np.cos(to), np.sin(to)))
    q = xy[:, None] + out[:, None] * d[None, :, None]
    on = shapely.contains_xy(walks, q[..., 0], q[..., 1])
    mid = len(d) // 2
    back = np.cumprod(on[:, mid:], 1).sum(1)                 # steps on the sidewalk away from the road
    front = np.cumprod(on[:, mid::-1], 1).sum(1)
    tight = on[:, mid] & ((back + front - 1) * 0.2 < NARROW)
    behind = xy + out * (back * 0.2 + 0.45)[:, None]
    free = tight & p.clear(behind, wall=0.5, road=0.35) & ~shapely.contains_xy(walks, behind[:, 0], behind[:, 1])
    kerb = xy - out * np.maximum(front - 1, 0)[:, None] * 0.2
    kerb = np.where((tight & p.clear(kerb, wall=0.3, road=0.35))[:, None], kerb, xy)
    return np.where(free[:, None], behind, kerb), tight & ~free


def _streets(w, p, rng, pal, busy):
    """Lights, trees, hydrants and bins on the kerb side of the sidewalks, behind narrow ones. Only lamps may narrow a sidewalk."""
    rows, walks = {}, cover(w, "sidewalk")
    shapely.prepare(walks)
    slim = [n for n in pal["street"] if n not in TRUNK] or pal["street"]
    for r in w.roads:
        if r.cls in STREETS and not r.bridge and not r.tunnel:
            xy, to = _along(r.line, 2.0, r.width / 2 + 0.55)
            ok = p.clear(xy, wall=0.5, road=0.35)
            rows[r.id] = (r, *_aside(p, walks, xy[ok], to[ok]), to[ok])
    for r, xy, _, to in rows.values():
        big = r.cls in ("trunk", "primary", "secondary", "tertiary")
        for (x, y), a in zip(xy, to):
            p.add("prop_streetlight_01" if big else "prop_streetlight_03", x, y, a - FRONT, room=1.5,
                  same=28.0 if big else 38.0)
    for r in w.roads:                                        # where the houses leave no room for that, lamps stand close to them
        if r.id in rows:
            xy, to = _along(r.line, 2.0, r.width / 2 + 0.4)
            ok = p.clear(xy, wall=0.3, road=0.2)
            xy, to = xy[ok], to[ok]
            city = np.zeros(len(xy), bool)                   # between house fronts they alternate from side to side
            if len(xy) and p.walls is not None:
                city[p.walls.query(shapely.points(xy), predicate="dwithin", distance=4.0)[0]] = True
            for (x, y), a, c in zip(xy, to, city):
                p.add("prop_streetlight_03", x, y, a - FRONT, room=1.0, same=19.0 if c else 38.0)
    known = any(f.cls == "fire_hydrant" for f in w.features)
    for r, xy, tight, to in rows.values():
        xy, to = xy[~tight], to[~tight]
        shops = busy(xy)
        chance = rng.random((len(xy), 4))
        for k, ((x, y), a) in enumerate(zip(xy, to)):
            if shops[k]:
                if chance[k, 0] < 0.25:
                    p.add("prop_bin_05a", x, y, a - FRONT, room=1.2, same=45.0)
                if chance[k, 0] > 0.9:
                    p.add("prop_news_disp_02a", x, y, a - FRONT + math.pi, room=1.2, same=90.0)
            if not known and chance[k, 1] < 0.2:
                p.add("prop_fire_hydrant_1", x, y, a - FRONT, room=1.2, same=110.0)
            if w.canopy is None and chance[k, 2] < 0.3:
                tree = slim[int(chance[k, 3] * len(slim))]
                p.add(tree, x, y, chance[k, 0] * 6.283, 0.75 + 0.3 * chance[k, 1], room=3.5, same=10.0)


def lights(w):
    """Traffic lights are placed before anything else, so that street names can hang on them. Sets `w.lights`: [(x, y, direction of
    the traffic, names of the streets it comes to, junction or None)]."""
    if getattr(w, "lights", None) is None:
        w.lights, w.placer = [], Placer(w)
        _lights(w.placer, w)
    return w.lights


def _lights(p, w):
    """Traffic lights. North America hangs its lights beyond a crossing, elsewhere they stand at the stop line."""
    found, beyond = junctions.find(w), -170 < w.lon0 < -52

    def corner(at, step, far=9.0):
        """Points from `at` along `step` that are clear of the carriageway, the first ones."""
        pts = at + step * np.arange(0.0, far, 0.4)[:, None]
        return pts[p.clear(pts, wall=0.4, road=0.4)][:8]

    def put(model, at, step, travel, same, j=None, names=(), far=9.0):
        for q in corner(at, step / max(np.hypot(*step), 1e-6), far):
            if p.add(model, *map(float, q), math.atan2(travel[1], travel[0]) - math.pi / 2, room=0.9, same=same):
                w.lights.append((float(q[0]), float(q[1]), travel, names, j))
                return True
        return False

    lit = [j for j in found if j.signals]
    for j in lit:
        near = [o.point - j.point for o in lit if o is not j and np.hypot(*(o.point - j.point)) < 34 and any(x.road.oneway for x in o.arms)]
        for a in j.arms:
            travel = -a.direction                      # of cars arriving through this arm
            right = np.array((travel[1], -travel[0]))
            if not a.inbound or a.inner or any(v @ a.direction > 0.85 * np.hypot(*v) and abs(v @ right) < 6 for v in near):
                continue                               # between the halves of a divided street
            model = "prop_traffic_01a" if a.road.width > 9 else "prop_traffic_01d"
            edge = junctions.trim(a, j)
            names = [o.road.name for k in lit if k.group == j.group for o in k.arms if abs(o.direction @ travel) < 0.87]
            names = junctions.once(names, a.road.name)
            if beyond:
                depth = max([v @ travel for v in near if abs(v @ right) < 14] or [0.0])
                across = max([o.road.width for o in j.arms if abs(o.direction @ travel) < 0.7] or [6.0]) / 2
                at = j.point + travel * (max(depth, 0.0) + across) + right * a.road.width / 2
                # where a street comes in at a slant the corner is further on, and straight ahead
                put(model, at, travel + right, travel, 1.5, j, names) or put(model, at + right * 0.5, travel, travel, 1.5, j, names, 26.0)
            elif a.free > edge:
                put(model, j.point - travel * (edge + 0.5) + right * (a.road.width / 2 + 0.5), right, travel, 1.5, j, names)
    for r, at, travel in w.midblock:                   # lights for people crossing between junctions
        line = shapely.LineString(r.line)
        q, o = (np.array(line.interpolate(float(np.clip(at + d, 0, line.length))).coords[0]) for d in (-1, 1))
        u = (o - q) / max(np.hypot(*(o - q)), 1e-6)
        for t in (u, -u):
            if travel is None or t @ travel > 0:
                right = np.array((t[1], -t[0]))
                put("prop_traffic_01a" if r.width > 9 else "prop_traffic_01d", (q + o) / 2 + t * 2.0 + right * (r.width / 2 + 0.5), right, t, 1.5)


def _stops(p, w):
    """Stop signs at the junctions."""
    def put(at, step, travel):
        pts = at + step / max(np.hypot(*step), 1e-6) * np.arange(0.0, 9.0, 0.4)[:, None]
        for q in pts[p.clear(pts, wall=0.4, road=0.4)][:8]:
            if p.add("prop_sign_road_01a", *map(float, q), math.atan2(travel[1], travel[0]) - math.pi / 2, room=0.9, same=3.0):
                return True
        return False

    for j in junctions.find(w):
        for a in j.arms:
            if j.signals or a.control != "stop" or not a.inbound:
                continue
            edge, travel = junctions.trim(a, j), -a.direction
            back = a.sign_at if a.sign_at and edge < a.sign_at < edge + 14 else edge + 1.0
            line = shapely.LineString(a.road.line)
            right = np.array((travel[1], -travel[0]))
            for more in np.arange(0.0, 11.0, 1.5):           # no room beside the line, as in a sharp corner: a little before it
                q = np.array(line.interpolate(float(np.clip(a.at + a.way * (back + more), 0, line.length))).coords[0])
                if put(q + right * (a.road.width / 2 + 0.6), right, travel):
                    break
    for r, at, travel, kind in w.exits:
        if kind == "stop":
            right = np.array((travel[1], -travel[0]))
            put(np.array(shapely.LineString(r.line).interpolate(at).coords[0]) + right * (r.width / 2 + 0.6), right, travel)


MAPPED = {"fire_hydrant": "prop_fire_hydrant_1", "bench": "prop_bench_01a", "waste_basket": "prop_bin_05a",
          "post_box": "prop_postbox_01a", "bus_stop": "prop_busstop_02", "street_lamp": "prop_streetlight_03",
          "power_pole": "prop_telegraph_01b", "utility_pole": "prop_telegraph_01b", "bollard": "prop_bollard_02a",
          "picnic_table": "prop_picnictable_02", "recycling": "prop_dumpster_01a", "transformer": "prop_elecbox_05a"}
AWAY = {"postbox", "elecbox"}        # these turn their back to the road


def _mapped(w, p, rng, pal):
    """Objects that are in the map data, moved off the road and out of walls where needed."""
    ring = np.array([(r * math.cos(t), r * math.sin(t)) for r in (0.0, 1.0, 2.0, 3.5, 5.0, 7.0) for t in np.arange(0, 6.2, 0.52)])
    streets = [r for r in w.roads if r.drivable]
    tree = shapely.STRtree([shapely.LineString(r.line) for r in streets]) if streets else None
    paths = [r for r in w.roads if not r.drivable and not r.tunnel and len(r.line) > 1]
    trails, lots = shapely.STRtree([shapely.LineString(r.line).buffer(r.width / 2 + 0.6, quad_segs=2) for r in paths]), cover(w, "parking", "lot")
    shapely.prepare(lots)
    for f in w.features:
        name, scale = MAPPED.get(f.cls), 1.0
        if f.cls == "tree":
            seen = float(w.canopy.value(f.x, f.y)) if w.canopy else 0.0
            tall = _metres(f.tags.get("height")) or (1.15 * seen + 0.5 if seen > 3 else 7.0 + 4.0 * rng.random())
            name, scale = nature.fit(MODELS, climate.species(f.tags) or pal["park"], min(tall, 34.0), rng.random())
        if not name:
            continue
        kind = MODELS[name].kind
        gap = 1.6 if kind == "busstop" else 0.5
        pts = ring + (f.x, f.y)
        ok = np.flatnonzero(p.clear(pts, wall=gap, road=gap))
        if not len(ok):
            continue
        if kind in ("bench", "bin", "table"):                # beside a path, not across it
            on = np.zeros(len(pts), bool)
            on[trails.query(shapely.points(pts), predicate="within")[0]] = True
            beside = ok[~on[ok]]
            if not len(beside) and lots.dwithin(shapely.Point(f.x, f.y), 4.0):
                continue
            ok = beside if len(beside) else ok
        x, y = pts[ok[0]]
        yaw = rng.random() * 6.283
        if tree is not None and kind != "tree":
            line = tree.geometries[tree.nearest(shapely.Point(x, y))]
            q = shapely.line_interpolate_point(line, shapely.line_locate_point(line, shapely.Point(x, y)))
            to = math.atan2(q.y - y, q.x - x)
            yaw = to if kind == "pole" else to - FRONT + (math.pi if kind in AWAY else 0.0)
        if kind == "tree" and not p.roomy(name, x, y, scale):
            name, scale = nature.fit(MODELS, [n for n in pal["street"] if n not in TRUNK] or pal["street"], min(tall, 34.0), rng.random())
        p.add(name, float(x), float(y), yaw, scale, room=0.8 if kind != "busstop" else 2.0)


def _metres(text) -> float | None:
    """A height as mappers write it."""
    try:
        return float(np.clip(float(str(text).replace("m", "").replace(",", ".").strip()), 1.5, 40.0))
    except ValueError:
        return None


def _jitter(w, step, rng):
    xs, ys = np.arange(w.x0, w.x1, step), np.arange(w.y0, w.y1, step)
    g = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    return g + rng.random(g.shape) * step


def _green(w, p, rng, pal):
    """Forests, parks, gardens and open ground."""
    grass = cover(w, "grass", "forest", "meadow", "scrub", "dirt", "gravel", "moss", "desert")
    mapped = lambda names: shapely.union_all([a.poly for a in w.areas if a.cls in names]).intersection(grass)
    forest, open_ = mapped(FOREST), mapped(OPEN).buffer(3.5, quad_segs=2)       # crowns stay off the fields as well
    park = mapped(PARK).difference(forest).difference(open_)
    for g in (grass, forest, open_, park):
        shapely.prepare(g)
    inside = lambda g, q: shapely.contains_xy(g, q[:, 0], q[:, 1]) if not g.is_empty else np.zeros(len(q), bool)
    budget = w.options.plants - sum(MODELS[i[0]].kind in ("tree", "bush") for i in p.items)

    def scatter(q, ok, names, lo, hi, wall, road, room):
        q = q[ok]
        q = q[p.clear(q, wall=wall, road=road)]
        pick, turn, size = rng.random((3, len(q)))
        return [(names[int(a * len(names))], float(x), float(y), t * 6.283, lo + (hi - lo) * s, room)
                for (x, y), a, t, s in zip(q, pick, turn, size)]

    real = w.canopy is not None
    if real:
        nature.plant(w, p, rng, MODELS, int(budget * 0.8))
        budget = w.options.plants - sum(MODELS[i[0]].kind in ("tree", "bush") for i in p.items)
    drylands.plant(w, p, rng, int(w.options.plants * 0.75))
    nature.litter(w, p, rng, w.options.plants // 6)
    q = _jitter(w, 7.0, rng)
    plants = [] if real else scatter(q, inside(forest, q) & (rng.random(len(q)) < 0.8), pal["forest"], 0.7, 1.2, 3.5, 2.5, 3.0)
    q = _jitter(w, 9.0, rng)
    plants += scatter(q, inside(forest, q) & (rng.random(len(q)) < 0.7), pal["under"], 0.8, 1.3, 1.5, 1.2, 1.0)
    q = _jitter(w, 13.0, rng)
    plants += [] if real else scatter(q, inside(park, q) & (rng.random(len(q)) < 0.45), pal["park"], 0.8, 1.1, 5.0, 2.5, 5.0)
    q = _jitter(w, 11.0, rng)
    yard = inside(grass, q) & ~inside(forest, q) & ~inside(park, q) & ~inside(open_, q)
    near = np.zeros(len(q), bool)
    if p.walls is not None:
        near[p.walls.query(shapely.points(q), predicate="dwithin", distance=22.0)[0]] = True
    plants += [] if real else scatter(q, yard & (rng.random(len(q)) < np.where(near, 0.4, 0.15)), pal["yard"], 0.55, 0.95, 3.2, 1.8, 4.0)
    q = _jitter(w, 6.0, rng)
    close = np.zeros(len(q), bool)
    if p.walls is not None:
        close[p.walls.query(shapely.points(q), predicate="dwithin", distance=4.0)[0]] = True
    plants += scatter(q, inside(grass, q) & close & (rng.random(len(q)) < 0.3), pal["bush"], 0.7, 1.0, 1.1, 1.0, 1.0)
    if len(plants) > budget:                     # thin out evenly instead of leaving a bare corner
        plants = [plants[i] for i in np.sort(rng.permutation(len(plants))[:max(budget, 0)])]
    walks = cover(w, "sidewalk")
    shapely.prepare(walks)
    for name, x, y, turn, scale, room in plants:
        if not shapely.contains_xy(walks, x, y):
            p.add(name, x, y, turn, scale, room=room)


def _platforms(w, p, rng):
    """Benches, bins and lamps along the middle of railroad platforms."""
    for shape, _ in getattr(w, "platforms", ()):
        c = np.asarray(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:4]
        a, b = max(((c[0] + c[3], c[1] + c[2]), (c[0] + c[1], c[2] + c[3])), key=lambda e: np.hypot(*(e[1] - e[0])))
        a, b = a / 2, b / 2
        long = float(np.hypot(*(b - a)))
        turn = math.atan2(*(b - a)[::-1])
        for i, s in enumerate(np.arange(9.0, long - 8.0, 7.0)):
            q = a + (b - a) * s / long
            if shape.buffer(-0.7).contains(shapely.Point(q)) and p.clear([q], wall=0.8, road=1.2)[0]:
                p.add(("prop_streetlight_03", "prop_bench_01a", "prop_bin_05a", "prop_bench_01a")[i % 4], *q, turn + math.pi / 2 - FRONT, room=1.2)


def _parks(w, p, rng):
    """Benches, bins and lamps along the paths of parks, picnic tables on the lawns, seats at playgrounds."""
    parks = [a.poly for a in w.areas if a.cls in PARK]
    if not parks:
        return
    green = shapely.union_all(parks)
    shapely.prepare(green)
    for r in w.roads:
        if r.cls not in ("footway", "path", "pedestrian", "cycleway", "track") or r.bridge or r.tunnel:
            continue
        xy, to = _along(r.line, 4.0, r.width / 2 + 0.9)
        if not len(xy):
            continue
        ok = shapely.contains_xy(green, xy[:, 0], xy[:, 1]) & p.clear(xy, wall=1.0, road=1.0)
        for (x, y), a, c in zip(xy[ok], to[ok], rng.random(ok.sum())):
            if c < 0.45:
                p.add("prop_bench_01a", x, y, a - FRONT, room=1.4, same=26.0)
            elif c < 0.6:
                p.add("prop_bin_05a", x, y, a - FRONT, room=1.4, same=45.0)
            elif c > 0.75:
                p.add("prop_streetlight_03", x, y, a - FRONT, room=1.4, same=30.0)
    for a in w.areas:
        if a.cls in ("playground", "pitch") and not any(v.outline.intersects(a.poly) for v in getattr(w, "venues", ())):      # seats facing it
            ring = shapely.LineString(shapely.buffer(a.poly, 1.6).simplify(0.8).exterior.coords)
            for s in np.arange(4.0, ring.length, 19.0):
                q = ring.interpolate(s)
                c = a.poly.representative_point()
                if p.clear([(q.x, q.y)], wall=1.0, road=1.0)[0]:
                    p.add("prop_bench_01a", q.x, q.y, math.atan2(c.y - q.y, c.x - q.x) - FRONT, room=1.6, same=17.0)
    lawn = green.intersection(cover(w, "grass")).difference(shapely.union_all([a.poly for a in w.areas if a.cls in OPEN]))
    shapely.prepare(lawn)
    q = _jitter(w, 30.0, rng)
    q = q[shapely.contains_xy(lawn, q[:, 0], q[:, 1]) & p.clear(q, wall=4.0, road=3.0)] if not lawn.is_empty else q[:0]
    for x, y in q[rng.random(len(q)) < 0.35]:
        p.add("prop_picnictable_02", x, y, float(rng.random()) * 6.283, room=2.5)


def _parking(w, rng):
    """Parked cars (x, y, direction) in the bays the ground paints: 6 per 16.6 m on both sides of an aisle."""
    bays = [q for q in getattr(getattr(w, "strata", None), "patches", ()) if q.material == "parking"] 
    if not bays:
        bays = [Bays(a.poly, *_aisle(a.poly)) for a in w.areas if a.cls == "parking" and a.poly.area > 150]
    streets, walls = w.layers["road"], shapely.union_all([b.poly for b in w.buildings])
    out = []
    for q in bays:
        inner = q.geom.difference(walls).difference(streets)
        shapely.prepare(inner)
        u = np.array((math.cos(q.angle), math.sin(q.angle)))
        v = np.array((-u[1], u[0]))
        c = shapely.get_coordinates(q.geom) - q.origin
        s = (np.arange(math.floor((c @ u).min() / BAY), math.ceil((c @ u).max() / BAY)) + 0.5) * BAY
        for row in range(math.floor((c @ v).min() / MODULE), math.ceil((c @ v).max() / MODULE) + 1):
            for side in (-1, 1):
                at = q.origin + u * s[:, None] + v * (row * MODULE + side * 5.6)
                car = shapely.linestrings(np.stack((at - 2.1 * v, at + 2.1 * v), 1)).tolist()
                ok = shapely.covers(inner, shapely.buffer(car, 0.8, cap_style="flat")) if car else []
                for k in np.flatnonzero(ok & (rng.random(len(s)) < 0.45)):
                    out.append((*at[k], math.atan2(*(v * side)[::-1]) + (math.pi if rng.random() < 0.3 else 0.0)))
    out = [c for c in out if w.mine(c[0], c[1])]
    return [out[i] for i in np.sort(rng.permutation(len(out))[:w.options.cars])]


def _aisle(poly):
    """Middle and direction of the aisle of a plain car park."""
    c = shapely.get_coordinates(shapely.oriented_envelope(poly))[:4]
    if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
        c = np.roll(c, -1, 0)
    along, across = c[1] - c[0], c[2] - c[1]
    return c[0] + across / np.hypot(*across) * MODULE / 2, math.atan2(*along[::-1])


def _finish(m: Ymap, lo, hi, reach) -> bytes:
    m.entities_extents_min, m.entities_extents_max = Vector3(*map(float, lo)), Vector3(*map(float, hi))
    m.streaming_extents_min, m.streaming_extents_max = Vector3(*map(float, lo - reach)), Vector3(*map(float, hi + reach))
    m.build(auto_flags=True)
    return m.to_bytes()


def place(w, graph) -> Placer:
    rng = np.random.default_rng(jenk_hash(f"{w.lat0:.5f},{w.lon0:.5f},{w.x1:.0f}" + ("" if w.core is w.extent else f",{w.y1:.0f}")) & 0xFFFFFFFF)
    lights(w)
    pal, p = climate.palette(climate.of(w), -w.z_shift + 5.0), w.placer
    w.lights = w.placer = None                               # it gets filled now
    shops = shapely.STRtree([b.poly for b in w.buildings if b.kind in ("commercial", "office", "civic")])

    def busy(xy):
        out = np.zeros(len(xy), bool)
        if len(xy) and len(shops.geometries):
            out[shops.query(shapely.points(xy), predicate="dwithin", distance=12.0)[0]] = True
        return out

    for x, y in getattr(w, "poles", ()):                     # signs of our own stand there already
        p.grid.setdefault((int(x // 10), int(y // 10)), []).append((x, y, 0.8, "sign"))
    _stops(p, w)
    for model, x, y, yaw in getattr(w, "pumps", ()):          # gas pumps stand on their islands, whatever is around
        p.items.append((model, x, y, yaw, 1.0))
        p.grid.setdefault((int(x // 10), int(y // 10)), []).append((x, y, 2.0, "pump"))
    for model, x, y, yaw in getattr(w, "yard_gear", ()):
        p.items.append((model, float(x), float(y), float(yaw), 1.0))
        p.grid.setdefault((int(x // 10), int(y // 10)), []).append((float(x), float(y), 1.2, "yard"))
    _mapped(w, p, rng, pal)
    _streets(w, p, rng, pal, busy)
    for x, y in getattr(w, "planters", ()):                  # islands between parking bays
        near = [w.canopy.value(x + a, y + b) for a in (-3, 0, 3) for b in (-3, 0, 3)] if w.canopy else [9]
        p.add(str(rng.choice(pal["street"] if max(near) > 2.5 else pal["bush"])), x, y, float(rng.random()) * 6.283, 0.8, room=2.0)
    _parks(w, p, rng)
    _platforms(w, p, rng)
    _green(w, p, rng, pal)
    p.cars = _parking(w, rng)
    keep = w.mine([i[1] for i in p.items], [i[2] for i in p.items])
    p.items = [i for i, k in zip(p.items, keep) if k]
    return p


def build(w, graph, surface, origin, name: str, props: bool = True, cars: bool = True) -> dict[str, bytes]:
    """Placement files `<name>_props_XX.ymap`, one per 300 m cell, and `<name>_cars.ymap`."""
    p = place(w, graph)
    origin = np.asarray(origin, float)
    files: dict[str, bytes] = {}
    w.placed = [(MODELS[i[0]].kind, *i, MODELS[i[0]].height) for i in p.items]       # for the preview
    if props and p.items:
        xy = np.array([(i[1], i[2]) for i in p.items])
        z = surface(xy[:, 0], xy[:, 1]) + np.array([0.14 if MODELS[i[0]].kind == "pump" else LIFT.get(i[0], 0.0) for i in p.items])
        # a trunk on a slope must not show a gap on the downhill side
        ring = np.array([surface(xy[:, 0] + dx, xy[:, 1] + dy) for dx, dy in ((0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4))])
        drop = z - ring.min(0)
        cells: dict[tuple[int, int], list[int]] = {}
        for i, (x, y) in enumerate(xy):
            if drop[i] > (0.7 if MODELS[p.items[i][0]].kind == "bush" else 1.1) and MODELS[p.items[i][0]].kind in ("tree", "bush"):
                continue                    # on the edge of a wall
            cells.setdefault((int((x - w.core.bounds[0]) // CELL), int((y - w.core.bounds[1]) // CELL)), []).append(i)
        guid = jenk_hash(name) & 0x7FFF0000
        for k, (_, members) in enumerate(sorted(cells.items())):
            m, box, reach = Ymap(name=f"{name}_props_{k:02d}"), [], 0.0
            for i in members:
                model, x, y, yaw, scale = p.items[i]
                info = MODELS[model]
                plant = info.kind in ("tree", "bush", "rock", "wood")
                pos = origin + (x, y, z[i] - max(drop[i], 0.0) - 0.05 if plant else z[i])
                # the file stores the inverse of the world rotation
                m.entity(model, position=Vector3(*map(float, pos)),
                         rotation=Quaternion(0.0, 0.0, -math.sin(yaw / 2), math.cos(yaw / 2)),
                         scale_xy=float(scale), scale_z=float(scale), lod_dist=info.lod, guid=guid + i + 1,
                         flags=YmapEntityFlags(VANILLA_FLAGS | (0 if info.kind in ("tree", "light", "signal") else LOW_PRIORITY)),
                         lod_level=YmapLodLevel.DEPTH_ORPHANHD, priority_level=0 if info.lod > 0 or info.kind in ("light", "signal", "stop") else 1)
                box += [pos - (6, 6, 1), pos + (6, 6, info.height * scale + 1)]
                reach = max(reach, info.lod if info.lod > 0 else REACH)
            files[f"{m.name}.ymap"] = _finish(m, np.min(box, 0), np.max(box, 0), reach)
    if cars and p.cars:
        m, box = Ymap(name=f"{name}_cars"), []
        q = np.array(p.cars)
        for (x, y, a), h in zip(q, surface(q[:, 0], q[:, 1])):
            pos = origin + (x, y, h)
            m.car_generators.append(CarGen(position=Vector3(*map(float, pos)), orient_x=5.0 * math.cos(a),
                                           orient_y=5.0 * math.sin(a), perpendicular_length=2.6, car_model=0,
                                           flags=CAR_FLAGS))
            box += [pos - 4, pos + 4]
        files[f"{m.name}.ymap"] = _finish(m, np.min(box, 0), np.max(box, 0), 100.0)
    return files
