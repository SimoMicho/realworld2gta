"""Lanes, junction control, signs and sidewalks. No network: python tests/test_roads.py"""
import math
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import index_signs  # noqa: E402
from rw2gta import access, aerial, bridges, ground, guide, junctions, lanes, look, lots, mesh, osm, pavements, pipeline, props, rail, roads, signs, terrain, traffic, turns  # noqa: E402
from rw2gta.world import Area, Building, Feature, Road, World, add_signs, split_road  # noqa: E402


def crossing(lat=42.0, lon=-88.0, features=(), main=None, side=None, water=None) -> World:
    """A main street from west to east and a side street from south to north, with houses, on flat ground."""
    w = World.around(lat, lon, 400.0)
    w.dem_step, w.dem = 5.0, np.full((81, 81), 8.0)
    if water is not None:
        w.water = water
    w.roads = [Road("main", np.array([(-200.0, 0), (0, 0), (200, 0)]), "secondary", 11.0, 2, False, "Main Street", tags=main or {},
                    connectors=[("w", 0.0), ("x", 0.5), ("e", 1.0)], speed=(35, "mph")),
               Road("side", np.array([(0.0, -200), (0, 0), (0, 200)]), "residential", 8.0, 2, False, "Oak Avenue", tags=side or {},
                    connectors=[("s", 0.0), ("x", 0.5), ("n", 1.0)], speed=(25, "mph"))]
    w.buildings = [Building(f"h{x}{y}", box(x, y, x + 10, y + 10), 6.0, 2, "house", True) for x in (-90, -40, 30, 80) for y in (-60, 25)]
    w.features = list(features)
    lanes.assign(w)
    return w


def planned(w):
    terrain.grade(w)
    w.strata = ground.plan(w, pipeline.tiles_for(w))
    return w


def test_lane_tags():
    f = lanes.from_tags
    assert f({"lanes": "4"}, False, True)[:3] == (2, 2, 0)
    assert f({"lanes": "5"}, False, True)[:3] == (2, 2, 1)               # a shared turn lane in the middle
    assert f({"lanes": "5", "lanes:forward": "3", "lanes:backward": "2", "turn:lanes:forward": "left||"}, False, True) == (3, 2, 0, ((("left",), (), ()), ()))
    assert f({"lanes": "3", "lanes:both_ways": "1"}, False, False)[:3] == (1, 1, 1)
    assert f({"lanes": "3", "lanes:backward": "1"}, False, False)[:3] == (2, 1, 0)
    assert f({"turn:lanes": "left|through|through;right"}, True, False)[:3] == (3, 0, 0)
    assert f({"lanes": "1"}, False, False)[:3] == (1, 1, 0) and f({"name": "x"}, False, True) is None and f({"lanes": "many"}, True, True) is None
    assert lanes.metres("7,5 m") == 7.5 and abs(lanes.metres("24'6\"") - 7.4676) < 1e-6 and lanes.metres("wide") is None
    assert lanes.strips({"parking:right": "lane", "cycleway:left": "lane"}) == ((1.6, 2.2), (1.6, 0.0))


def test_lanes_run_on():
    w = crossing()
    a, b = (np.array(p, float) for p in (((-200, 50), (0, 50)), ((200, 50), (0, 50))))
    w.roads += [Road("a", a, "secondary", 11.0, 2, False, "Long Road", tags={"lanes": "5", "lanes:forward": "3", "lanes:backward": "2", "turn:lanes:forward": "left||"},
                     connectors=[("p", 0.0), ("q", 1.0)]),
                Road("b", b, "secondary", 11.0, 2, False, "Long Road", connectors=[("r", 0.0), ("q", 1.0)])]
    far = Road("far", np.array([(200.0, 0), (400, 0)]), "secondary", 11.0, 2, False, "Main Street", tags={"lanes": "4"}, connectors=[("e", 0.0), ("z", 1.0)])
    lanes.assign(w, [far])
    a, b = w.roads[-2:]
    assert (a.layout.forward, a.layout.backward) == (3, 2) and (b.layout.forward, b.layout.backward) == (2, 2)      # the turn lane ends
    assert w.roads[0].layout.known and w.roads[0].layout.forward == 2     # counted only outside the map
    assert abs(sum(a.layout.divide) / 2 - a.layout.lane / 2) < 1e-6 and roads.tapers(w)
    f, k, narrow, gap = traffic.lanes(a)
    assert (f, k, gap) == (3, 2, 0) and narrow


def test_planet_block():
    """A block of ways as in the planet file, written by hand."""
    def number(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])
    field = lambda n, b: number(n << 3 | 2) + number(len(b)) + b
    way = lambda i, tags: field(3, number(8) + number(i) + field(2, b"".join(number(k) for k, _ in tags)) + field(3, b"".join(number(v) for _, v in tags)))
    texts = [b"", b"lanes", b"4", b"name", "Rue de l'Été".encode()]
    block = field(1, b"".join(field(1, t) for t in texts)) + field(2, way(5, []) + way(70000, [(1, 2), (3, 4)])) + field(2, way(90000, [(1, 2)]) + bytes(40))
    assert osm.first_id(block)[0] == 3 and osm.first_id(block)[1] == 5
    assert osm.ways(block, {70000, 80000}) == {70000: {"lanes": "4", "name": "Rue de l'Été"}}
    blob = number(16) + number(len(block)) + field(3, zlib.compress(block))
    head = field(1, b"OSMData") + number(24) + number(len(blob))
    d = struct.pack(">I", len(head)) + head + blob
    start, length = osm.header(d, 0)
    end, begin = osm.packed(d[start:start + length])
    assert zlib.decompress(d[start + begin:start + end]) == block and d.find(osm.MARK) == 4


def test_signs_where_mapped():
    find = lambda *f, **kw: junctions.find(crossing(features=f, **kw))[0]
    arms = lambda j: {(a.road.id, a.way): a.control for a in j.arms if a.control}
    assert arms(find()) == {("side", 1): "stop", ("side", -1): "stop"}                                       # by habit
    assert arms(find(lat=50.0, lon=8.0)) == {("side", 1): "give_way", ("side", -1): "give_way"}
    j = find(Feature(0, -14, "stop", {"direction": "forward"}))
    assert arms(j) == {("side", -1): "stop"} and j.mapped and [a.sign_at for a in j.arms if a.control] == [14.0]
    assert find(Feature(0, 0, "stop", {"stop": "all"})).arms[0].control == "stop"
    assert find(Feature(-15, 0, "traffic_signals")).signals and not find(Feature(-120, 0, "traffic_signals")).signals
    w = crossing(features=[Feature(-120, 0, "traffic_signals")])
    junctions.find(w)
    assert len(w.midblock) == 1


def test_signs_stand_beside_the_road():
    w = planned(crossing(features=[Feature(0, -14, "stop")]))
    meshes = [mesh.MeshBuilder() for _ in pipeline.tiles_for(w)]
    signs.build(w, pipeline.tiles_for(w), meshes)
    kinds = {s[2] if isinstance(s[2], str) else s[2][1] for s in w.signs}
    assert {"speed_us:35", "Main Street", "Oak Avenue"} <= kinds
    assert not shapely.contains_xy(w.layers["road"], *np.array([s[:2] for s in w.signs]).T).any()
    assert {m for q in meshes for m, _ in q.parts} == {"signs0", "steel"} and w.sheets["signs0"].shape == (1024, 1024, 3)
    placed = [i for i in props.place(w, traffic.Graph(w)).items if props.MODELS[i[0]].kind == "stop"]
    assert len(placed) == 1 and placed[0][1] > 4 and placed[0][2] < -5     # right of the traffic from the south


def test_one_way_signs():
    for place, there, out in (((42.0, -88.0), "one_way_r", "no_entry"), ((48.0, 2.0), "one_way", "no_entry")):
        w = crossing(*place)
        a, b = w.roads[1], w.roads[1].line
        w.roads[1:] = [Road("in", b[:2], "residential", 6.0, 1, True, "Oak Avenue", connectors=[("s", 0.0), ("x", 1.0)]),
                       Road("out", b[1:], "residential", 6.0, 1, True, "Elm Street", connectors=[("x", 0.0), ("n", 1.0)])]
        lanes.assign(w)
        w.water = shapely.Polygon()
        planned(w)
        got = [(x, y, k) for x, y, _, k, _ in signs.plan(w) if isinstance(k, str)]
        assert any(k == there and y > 0 for _, y, k in got) and any(k == out and y < 0 for _, y, k in got), got


def test_single_signs():
    kinds = {"DE:274-30": "speed:30 km/h", "DE:274[50]": "speed:50 km/h", "GB:670[20]": "speed:20 mph", "US:R2-1[45]": "speed:45 mph", "FR:B14[30]": "speed:30 km/h",
             "DE:283-10": "no_stopping", "US:R1-1": "stop", "DE:1010-51,DE:250": "closed", "stop": "stop", "city_limit": None, "DE:274.1-30": None, "hazard": None}
    for code, kind in kinds.items():
        assert osm.sign_kind({"traffic_sign": code}) == kind, (code, osm.sign_kind({"traffic_sign": code}))
    assert osm.sign_kind({"traffic_sign": "maxspeed", "maxspeed": "30 mph"}) == "speed:30 mph"
    assert osm.facing({"direction": "W"}) == 270 and osm.facing({"direction": "95"}) == 95 and osm.facing({"direction": "forward"}) is None

    # a sign south of Main Street that looks west is read by traffic going east, whose kerb is the southern one
    w = crossing(48.0, 2.0)
    lon, lat = w.lon0 - 100 / (111320 * math.cos(math.radians(w.lat0))), w.lat0 - 7 / 111320
    add_signs(w, [(lon, lat, {"traffic_sign": "FR:B14[30]", "direction": "270"}), (lon, lat, {"traffic_sign": "city_limit"})])
    got = [s for s in signs.plan(planned(w)) if s[3] == "speed:30"]
    assert len(got) == 1 and got[0][1] < 0 and abs(got[0][0] + 100) < 5 and got[0][4][0] < -0.9, got
    # without a direction the side of the road tells it: the left one in Britain, where the game still keeps right
    w = crossing(51.9, -0.4)
    lon, lat = w.lon0 - 100 / (111320 * math.cos(math.radians(w.lat0))), w.lat0 + 7 / 111320
    add_signs(w, [(lon, lat, {"traffic_sign": "GB:670[20]"})])
    got = [s for s in signs.plan(planned(w)) if s[3] == "speed:20"]
    assert len(got) == 1 and got[0][1] < 0 and got[0][4][0] < -0.9, got
    # Overture has this stop sign already
    w = crossing(features=[Feature(0, -14, "stop")])
    add_signs(w, [(w.lon0, w.lat0 - 16 / 111320, {"traffic_sign": "US:R1-1"})])
    assert sum(f.cls == "stop" for f in w.features) == 1


def test_sign_file():
    """Signs of the file that comes with the app are found by place, also at the border of its cells."""
    with tempfile.TemporaryDirectory() as d:
        shipped, osm.SIGNS = osm.SIGNS, Path(d) / "signs.npz"
        try:
            index_signs.pack([(-88.00001, 42.0, {"traffic_sign": "US:R2-1[30]", "direction": "W"}), (-87.9999, 42.0001, {"traffic_sign": "stop", "direction": "forward"}),
                              (-88.0, 41.9999, {"traffic_sign": "city_limit"}), (12.5, -33.2, {"traffic_sign": "maxspeed", "maxspeed": "60"})])
            got = osm.signs((-88.001, 41.999, -87.999, 42.001))
            assert {(x, y, *sorted(t.items())) for x, y, t in got} == {(-88.00001, 42.0, ("direction", "270"), ("shows", "speed:30 mph")),
                                                                      (-87.9999, 42.0001, ("direction", "forward"), ("shows", "stop"))}, got
            assert len(osm.signs((12.4, -33.3, 12.6, -33.1))) == 1 and not osm.signs((0, 0, 0.1, 0.1))
        finally:
            osm.SIGNS = shipped


def test_lines_open_where_a_road_divides():
    w = crossing()
    both = dict(cls="secondary", name="Main Street")
    w.roads = [Road("a", np.array([(-200.0, 0), (0, 0)]), width=15.0, lanes=4, oneway=False, connectors=[("w", 0.0), ("f", 1.0)], **both),
               Road("b", np.array([(0.0, 0), (30, -5), (200, -5)]), width=8.0, lanes=2, oneway=True, connectors=[("f", 0.0), ("e", 1.0)], **both),
               Road("c", np.array([(200.0, 5), (30, 5), (0, 0)]), width=8.0, lanes=2, oneway=True, connectors=[("e2", 0.0), ("f", 1.0)], **both),
               Road("d", np.array([(20.0, -4), (45, -2.5), (110, -2.5), (135, -5)]), width=3.6, lanes=1, oneway=True, connectors=[("p", 0.0), ("q", 1.0)], **both)]
    lanes.assign(w)
    yellow = shapely.union_all([q.geom for q in planned(w).strata.patches if q.material == "mark_yellow"])
    before = 0.0
    for x in (4, 10, 16, 60, 90, 150):                       # always one line for each direction, which never meet
        cut = [g.centroid.y for g in shapely.get_parts(yellow.intersection(LineString([(x, -9), (x, 9)])).buffer(0.01))]
        assert len(cut) == 2 and max(cut) - min(cut) > 0.1, (x, cut)
        assert x > 20 or max(cut) - min(cut) >= before - 0.05, (x, cut, before)
        before = max(cut) - min(cut)


def test_turn_lane_line_joins():
    """The yellow line of a carriageway runs on along the turn lane that leaves it, without a stub beside it."""
    w = crossing()
    both = dict(cls="secondary", name="Main Street", oneway=True)
    w.roads = [Road("a", np.array([(0.0, 0), (60, 0)]), width=8.0, lanes=2, connectors=[("s", 0.0), ("p", 1.0)], **both),
               Road("b", np.array([(60.0, 0), (75, 3), (160, 3)]), width=3.6, lanes=1, connectors=[("p", 0.0), ("q", 1.0)], **both),
               Road("c", np.array([(60.0, 0), (75, -2), (160, -2)]), width=8.0, lanes=2, connectors=[("p", 0.0), ("e", 1.0)], **both),
               Road("d", np.array([(160.0, 9), (0, 9)]), width=8.0, lanes=2, connectors=[("e2", 0.0), ("s2", 1.0)], **both)]
    lanes.assign(w)
    ends = {}
    for k, (at, by, along), opposed in roads._dividers(w, [0, 1, 2, 3]):
        line = LineString(w.roads[k].line)
        for i, name in ((0, "start"), (-1, "end")):
            p, q = (np.array(line.interpolate(s).coords[0]) for s in ((0, 0.5) if i == 0 else (line.length - 0.5, line.length)))
            t = (q - p) / 0.5
            ends[w.roads[k].id, name, opposed] = (p if i == 0 else q) + np.array((-t[1], t[0])) * by[i] + t * along[i]
    assert np.hypot(*(ends["a", "end", True] - ends["b", "start", True])) < 0.01, ends


def test_underside_of_bridges_is_lit():
    w = crossing(water=box(-200, 30, 200, 90))
    w.roads[1].bridge = True
    planned(w)
    tiles = pipeline.tiles_for(w)
    meshes = [mesh.MeshBuilder() for _ in tiles]
    bridges.build(w, w.strata, tiles, meshes)
    look.shade(w, meshes, [], [])
    faces = [(nrm, col) for m in meshes for (mat, _), items in m.parts.items() if mat == "bridge" for _, _, nrm, col, _ in items]
    normals, colours = (np.concatenate(v) for v in zip(*faces))
    below = normals[:, 2] < -0.2
    assert below.any() and normals[:, 2].min() > -0.5 and colours[below, 0].min() == 1.0 and colours[below, 1].min() > look.INDOOR


def test_nothing_in_front_of_doors():
    w = planned(crossing())
    w.doors = [((20.0, y), (21.0, y)) for y in (-8.0, 8.0)]
    p = props.Placer(w)
    assert not p.clear([(20.5, 7.4), (20.5, -7.4)], wall=0, road=0).any() and p.clear([(24.0, 7.4)], wall=0, road=0).all()


def test_narrow_sidewalks_stay_free():
    w = planned(crossing(main={"sidewalk": "both"}, side={"sidewalk": "both"}))
    walks = w.layers["sidewalk"]
    wide = walks.buffer(-props.NARROW / 2 + 0.1).buffer(props.NARROW / 2)
    items = [i for i in props.place(w, traffic.Graph(w)).items if props.MODELS[i[0]].kind in ("tree", "bin", "hydrant", "bench")]
    blocked = [i for i in items if walks.contains(Point(i[1], i[2])) and not wide.contains(Point(i[1], i[2]))]
    assert len(items) > 10 and not blocked, blocked


def test_pavement():
    walk = lambda y, **kw: Road(f"walk{y}", np.array([(-200.0, y), (200, y)]), "footway", 1.8, 1, False, subclass="sidewalk", **kw)
    w = crossing(main={"lanes": "4", "sidewalk:left": "separate", "sidewalk:right": "no"}, side={"sidewalk": "no"})
    w.roads += [walk(6.0), Road("yard", np.array([(60.0, 0), (60, 60)]), "service", 4.5, 1, False, connectors=[("y", 0.0)])]
    planned(w)
    side = w.layers["sidewalk"]
    kerb = w.roads[0].width / 2
    assert shapely.contains_xy(side, 120, kerb + 1) and not shapely.contains_xy(side, 120, -kerb - 1)     # mapped under the wide street: moved to the kerb
    assert not shapely.contains_xy(side, 4.8, 120) and not side.intersection(w.layers["road"]).area > 0.5
    w = crossing(main={"sidewalk": "separate"}, side={"sidewalk": "no"})
    w.roads += [walk(9.0), Road("yard", np.array([(60.0, 0), (60, 60)]), "service", 4.5, 1, False, connectors=[("y", 0.0)])]
    planned(w)
    over = w.strata.patches[int(w.strata.label(np.array([60.0]), np.array([9.0]))[0])]
    assert over.material == "sidewalk" and over.kind == ground.ROAD        # it runs on across the drive
    assert not shapely.contains_xy(w.layers["sidewalk"], 60, 9)            # but nobody waits in the drive


def test_bridge_reaches_level_ground():
    """A quay road passes right beside the end of a bridge: the deck goes on until both its pavements lie on the ground."""
    w = crossing(water=box(-200, 30, 200, 90))
    w.dem[:] = np.where(np.abs(np.arange(81) * 5.0 - 200 - 15)[:, None] < 12, 3.0, 9.0)
    main, side = w.roads
    w.buildings = []
    w.roads = [Road("a", np.array([(0.0, -200), (0, 24)]), "secondary", 11.0, 2, False, connectors=[("s", 0.0), ("b", 1.0)]),
               Road("bridge", np.array([(0.0, 24), (0, 96)]), "secondary", 11.0, 2, False, connectors=[("b", 0.0), ("c", 1.0)], bridge=True, level=1),
               Road("c", np.array([(0.0, 96), (0, 200)]), "secondary", 11.0, 2, False, connectors=[("c", 0.0), ("n", 1.0)]),
               Road("quay", np.array([(9.5, 14.0), (200, 14)]), "service", 4.0, 1, False, connectors=[("q", 0.0)]),
               Road("p", np.array([(8.0, 20), (8.0, 100)]), "footway", 1.8, 1, False, bridge=True, level=1, subclass="sidewalk")]
    lanes.assign(w)
    planned(w)
    decks = w.strata.decks
    assert len(decks) == 1 and decks[0].edge > 8.5                         # the walk beside it is part of it
    r = decks[0].road
    assert len(r.z) == len(r.line) and all(0 <= f <= 1 for q in w.roads for _, f in q.connectors)
    a = next(q for q in w.roads if q.id == "a")
    assert np.allclose(a.line[-1], r.line[0]) and abs(a.z[-1] - r.z[0]) < 0.01


def test_room_to_turn():
    """Houses at the kerb of narrow streets lose the corner that cars would hit, and nothing else."""
    w = crossing()
    for r in w.roads:
        r.cls, r.width, r.layout = "residential", 4.4, None
    lanes.assign(w)
    k = w.roads[0].width / 2 + 0.3
    houses = [box(k, k, 20, 16), box(-20, k, -k, 16), box(40, -k - 9, 52, -1.0), box(60, k + 4, 72, 24), box(-60, -3, -40, 14)]
    w.buildings = [Building(f"h{i}", g, 6.0, 2, "house", True) for i, g in enumerate(houses)]
    n = turns.clear(w)
    corner, other, street, far, across = [b.poly for b in w.buildings]
    assert n >= 3 and len(w.turns) == 8
    for g, old in ((corner, houses[0]), (other, houses[1])):
        assert 0.3 < old.area - g.area < 30 and g.is_valid and old.buffer(0.01).covers(g)
        assert max(g.intersection(t).area for t in w.turns) < 0.1
    assert street.bounds[3] <= -1.35 and street.area > 0.9 * houses[2].area           # stood in the street
    assert far.equals(houses[3]) and across.equals(houses[4])                         # not in the way; too much to lose
    g = traffic.Graph(w)
    assert g.links and not any(-59 < g.xy[i][0] < -41 for l in g.links for i in (l.a, l.b))      # nobody drives through it


def _divided(size=14.0):
    """Two divided streets that cross: four places in the map where the driver sees one crossing."""
    w, h = crossing(), size / 2
    halves = [("e", [(-200, -h), (-h, -h), (h, -h), (200, -h)], "Main Street"), ("w", [(200, h), (h, h), (-h, h), (-200, h)], "Main Street"),
              ("n", [(h, -200), (h, -h), (h, h), (h, 200)], "Oak Avenue"), ("s", [(-h, 200), (-h, h), (-h, -h), (-h, -200)], "Oak Avenue")]
    at = {(-h, -h): "a", (h, -h): "b", (h, h): "c", (-h, h): "d"}
    w.roads = [Road(k, np.array(line, float), "secondary", 7.0, 2, True, name,
                    connectors=[(at.get(p, f"{k}{i}"), float(np.hypot(*np.subtract(p, line[0])) / 400)) for i, p in enumerate(line)]) for k, line, name in halves]
    w.buildings, w.features = [], [Feature(x, y, "traffic_signals") for x, y in at]
    lanes.assign(w)
    return w


def test_divided_streets_cross():
    w = planned(_divided())
    found = junctions.find(w)
    assert len(found) == 4 and len({j.group for j in found}) == 1 and all(j.signals for j in found)
    assert shapely.box(-7, -7, 7, 7).within(w.layers["road"].buffer(0.01))                 # no island in the middle
    paint, _ = roads.markings(w, w.layers["road"])
    assert paint["mark_white"].intersection(shapely.box(-3.4, -10, 3.4, 10)).area < 0.1      # and nobody has to stop there
    hung = signs.hung(w)
    assert len(hung) == 4 and all(names == ["Oak Avenue" if abs(t[0]) > 0.5 else "Main Street"] for _, _, t, names in hung)
    assert not [s for s in signs.plan(w) if isinstance(s[3], tuple)]                        # no poles with names any more
    w = _divided()
    w.features = []
    assert len({s[:2] for s in signs.plan(planned(w)) if isinstance(s[3], tuple)}) == 1      # one pole for all four


def _slanted():
    """A street that comes in at a slant and runs into a divided one, crossing its near half (Central and Kirchhoff Road)."""
    w = crossing()
    kind = dict(cls="secondary", oneway=True)
    w.roads = [Road("w", np.array([(200.0, 6), (-15, 6), (-200, 6)]), width=8.2, lanes=2, name="Central Road", connectors=[("w0", 0.0), ("a", 215 / 400), ("w1", 1.0)], **kind),
               Road("e", np.array([(-200.0, -6), (12, -6), (200, -6)]), width=8.2, lanes=2, name="Central Road", connectors=[("e0", 0.0), ("b", 0.53), ("e1", 1.0)], **kind),
               Road("k", np.array([(-115.0, 100), (-15, 6)]), width=8.2, lanes=2, name="Kirchhoff Road", connectors=[("k0", 0.0), ("a", 1.0)], **kind),
               Road("l", np.array([(-15.0, 6), (12, -6)]), width=6.2, lanes=1, name="Kirchhoff Road", connectors=[("a", 0.0), ("b", 1.0)], **kind)]
    w.buildings, w.features = [], [Feature(-15, 6, "traffic_signals"), Feature(12, -6, "traffic_signals")]
    lanes.assign(w)
    return w


def test_slanted_street_into_divided_one():
    w = planned(_slanted())
    found = junctions.find(w)
    assert len(found) == 2 and len({j.group for j in found}) == 1 and all(j.signals for j in found)
    assert {a.road.id for j in found for a in j.arms if a.inner} == {"l"}
    lit = sorted(tuple(np.round(travel, 1)) for _, _, travel, _, _ in props.lights(w))
    assert lit == [(-1.0, 0.0), (0.7, -0.7), (1.0, 0.0)], lit                              # a light for each way in, none for the piece between
    assert roads.markings(w, w.layers["road"])[0]["mark_white"].intersection(shapely.box(-6, -4, 6, 3.5)).area < 0.1


def test_median_lines():
    """A side street on the right leaves the line along the median whole, a street through the median opens it, and nobody stops inside."""
    w = crossing()
    kind = dict(cls="secondary", oneway=True, name="Main Street", width=8.2, lanes=2)
    ends = lambda n, *f: [(f"{n}{i}", v) if isinstance(v, float) else v for i, v in enumerate(f)]
    w.roads = [Road("e", np.array([(-200.0, -7), (200, -7)]), connectors=ends("e", 0.0, ("t", 0.25), ("x", 0.75), 1.0), **kind),
               Road("w", np.array([(200.0, 7), (-200, 7)]), connectors=ends("w", 0.0, ("y", 0.25), 1.0), **kind),
               Road("t", np.array([(-100.0, -200), (-100, -7)]), "residential", 8.0, 2, False, "First Street", connectors=ends("t", 0.0, ("t", 1.0))),
               Road("x", np.array([(100.0, -200), (100, -7), (100, 7), (100, 200)]), "residential", 8.0, 2, False, "Second Street",
                    connectors=ends("x", 0.0, ("x", 193 / 400), ("y", 207 / 400), 1.0))]
    w.buildings = []
    lanes.assign(w)
    w = planned(w)
    paint = roads.markings(w, w.layers["road"])[0]
    line = lambda x: paint["mark_yellow"].intersection(LineString([(x, -10), (x, 0)])).length > 0.05
    assert all(line(x) for x in (*range(-180, -110, 3), -102, -100, -98, *range(-90, 90, 3))) and not line(100)        # only crosswalks interrupt it
    assert paint["mark_white"].intersection(box(96, -2.5, 104, 2.5)).area < 0.01
    assert {a.control for j in junctions.find(w) for a in j.arms if a.inner} == {"wait"}
    assert sum(i[0] == "prop_sign_road_01a" for i in props.place(w, traffic.Graph(w)).items) == 3


def test_roundabout_keeps_its_island():
    w = _divided()
    for r in w.roads:
        r.tags["junction"] = "roundabout"
    assert not junctions.middles(w)


def test_one_street_one_name():
    assert junctions.once(["Central Road", "West Central Road"], "South New Wilke Road") == ["Central Road"]
    assert junctions.once(["East Main Street", "West Main Street", "Oak Lane"]) == ["East Main Street", "Oak Lane"]
    assert junctions.once(["North Wilke Road", "Kirchoff Road"], "South Wilke Road") == ["Kirchoff Road"]
    assert junctions.once(["North Avenue", "South Avenue", "Rue Sainte-Catherine Est", "Rue Sainte-Catherine Ouest", ""]) == ["North Avenue", "South Avenue", "Rue Sainte-Catherine Est"]


def test_names_hang_on_lights():
    w = planned(crossing(features=[Feature(0, 0, "traffic_signals")]))
    meshes = [mesh.MeshBuilder() for _ in pipeline.tiles_for(w)]
    signs.build(w, pipeline.tiles_for(w), meshes)
    lights = [i for i in props.place(w, traffic.Graph(w)).items if props.MODELS[i[0]].kind == "signal"]
    names = [s for s in w.signs if isinstance(s[2], tuple)]
    assert len(lights) == 4 and {s[:2] for s in names} == {i[1:3] for i in lights} and "names0" in w.sheets
    for m in meshes:
        for (kind, _), items in m.parts.items():
            if kind == "names0":
                z = np.concatenate([np.asarray(pos) for pos, *_ in items])[:, 2]
                assert z.min() > 8 + 4.5 and z.max() < 8 + 5.6                              # over the lorries, under the arm


def test_letters():
    assert signs._plate("South Arlington Heights Road", "us") == "S Arlington Heights Rd"
    for name in ("Straße des 17. Juni", "Улица Пушкина", "Λεωφόρος Αθηνών", "Đường Nguyễn Huệ", "Łódzka"):
        assert signs._plate(name, "") == name
    assert signs._plate("宮益坂", "", "Miyamasu-zaka Avenue") == "Miyamasu-zaka Avenue" and signs._plate("宮益坂", "") is None


def _entrance(line, *, kind, features=(), **road):
    w = crossing(features=features)
    w.roads[0].connectors.append(("gate", 0.75))
    w.roads.append(Road("drive", np.array(line, float), "service", 4.5, 1, False, subclass="driveway", connectors=[("gate", 0.0)], **road))
    w.buildings = [Building("b", box(90, 20, 120, 50), 8.0, 2, kind, True)]
    w.junctions = None
    access.settle(w)
    lanes.assign(w)
    return w, w.roads[-1]


def test_entrances_are_roads():
    """The drive of a house is a slab, the way into a hospital is a road, and one with lights a crossing."""
    short, long = [(100, 0), (100, 20)], [(100, 0), (100, 18), (180, 18), (180, 120)]
    assert _entrance(short, kind="house")[1].subclass == "driveway"
    w, r = _entrance(short, kind="civic")
    assert r.subclass == "" and r.cls == "service"
    planned(w)
    assert shapely.contains_xy(w.layers["road"], 100, 12) and not shapely.contains_xy(w.layers["sidewalk"], 100, 7)
    assert _entrance(long, kind="house")[1].cls == "service" and _entrance(long, kind="house")[1].subclass == ""
    assert _entrance(long, kind="civic", name="North Drive")[1].cls == "unclassified"
    w, r = _entrance(short, kind="civic", features=[Feature(100.5, 1, "traffic_signals")])
    assert r.cls == "unclassified" and [j.signals for j in junctions.find(w) if j.key == "gate"] == [True] and not w.midblock
    assert _entrance(short, kind="civic", features=[Feature(1, 1, "traffic_signals")])[1].cls == "service"        # those of the next crossing


def test_driveway_in_a_tunnel():
    w = crossing()
    w.roads.append(Road("t", np.array([(60.0, 0), (60, 30)]), "service", 3.0, 1, False, subclass="driveway", tunnel=True, connectors=[("t0", 0.0), ("t1", 1.0)]))
    access.settle(w)                                         # used to end the whole generation (London, Westminster)


def test_pavements_from_the_photo():
    """Lawn from the kerb to the houses in the photo: no pavement. A pale line in it, or trees over it: as before."""
    def photo(w, lines):
        img = np.full((800, 800, 3), (70, 150, 70), np.uint8)
        for g, colour in [(LineString(r.line).buffer(r.width / 2), (120, 120, 122)) for r in w.roads] + lines:
            x, y = np.meshgrid((np.arange(800) + 0.5) / 2 - 200, 200 - (np.arange(800) + 0.5) / 2)
            img[shapely.contains_xy(g, x, y)] = colour
        return img
    walk, wood = (205, 200, 190), (20, 45, 20)
    line = lambda x: (LineString([(x, 12), (x, 195)]).buffer(0.8), walk)
    south = lambda w: planned(w).layers["sidewalk"].intersection(box(-9, -110, 9, -20)).area
    north = lambda w: w.layers["sidewalk"].intersection(box(-9, 20, 9, 110)).area
    for lines, bare in (([line(7.5), line(-7.5)], 2), ([line(7.5), line(-7.5), (box(-30, -190, 30, -12), wood)], 0)):
        w = crossing()
        w.buildings = [Building(f"h{x}{y}", box(x, y, x + 10, y + 10), 6.0, 2, "house", True) for x in (-30, 20) for y in range(-190, 180, 20) if abs(y + 5) > 20]
        w.roads[0].tags["sidewalk"] = "both"
        assert pavements.fill(w, photo(w, lines), ("secondary", "residential")) == bare
        assert (south(w) < 5) == (bare == 2) and north(w) > 100
    assert pavements.bare((0.0, 40, True), (0.6, 40, True)) == (True, False) and pavements.bare((0.0, 5, True), (0.0, 40, True)) == (False, False)
    assert pavements.bare((0.0, 40, False), (0.0, 40, False)) == (False, False)                # paved right at the kerb


def test_highway_signs():
    """Real words of the map data over the lanes, half a mile before, at the place where the ramp leaves, and on the way up."""
    w = World.around(42.0, -88.0, 2400.0)
    w.dem_step, w.dem = 5.0, np.full((481, 481), 8.0)
    road = lambda name, line, cls, at, **more: Road(name, np.array(line, float), cls, more.pop("width", 5.6), 1, more.pop("oneway", True), more.pop("label", ""), connectors=at, **more)
    w.roads = [road("i", [(-1190, 0), (0, 0)], "motorway", [("a", 0.0), ("x", 1.0)], width=15.6, tags={"ref": "I 90"}),
               road("j", [(0, 0), (1190, 0)], "motorway", [("x", 0.0), ("b", 1.0)], width=15.6, tags={"ref": "I 90"}),
               road("ramp", [(0, 0), (60, -9), (300, -120)], "motorway", [("x", 0.0), ("y", 1.0)], subclass="link",
                    tags={"destination": "Chicago;West Suburbs", "destination:ref": "I 290 East;IL 53 South", "junction:ref": "68A"}),
               road("up", [(300, -140), (420, -12), (600, 0)], "motorway", [("z", 0.0), ("m", 1.0)], subclass="link", tags={"destination:ref": "I 90 East Toll"}),
               road("s", [(300, -600), (300, -140), (300, -120), (300, -20)], "secondary", [("s", 0.0), ("z", 460 / 580), ("y", 480 / 580), ("t", 1.0)], width=9.0, oneway=False, label="Main Street")]
    found = guide.of(w)
    said = {(g.over, p.kind, p.number, p.routes, p.towns, p.arrow, p.note) for g in found for p, _ in g.panels}
    routes, towns = (("I", "290", "EAST"), ("IL", "53", "SOUTH")), ("Chicago", "West Suburbs")
    assert said == {(True, "guide", "68A", routes, towns, "right", ""), (False, "guide", "68A", routes, towns, "", "1/2 MILE"),
                    (False, "gore", "68A", (), (), "right", ""), (False, "guide", "", (("I", "90", "EAST TOLL"),), (), "", "")}, said
    for g in found:
        right = np.array((g.travel[1], -g.travel[0]))
        for s in g.posts:
            assert all(LineString(r.line).distance(Point((g.x, g.y) + right * s)) > r.width / 2 + 0.2 for r in w.roads)
    ahead = next(g for g in found if g.over)
    assert -40 < ahead.x < -10 and abs(ahead.panels[0][1]) < 9
    w.roads[2].tags = {}                                     # without words: the street it leads to
    w.guides = None
    assert any(p.towns == ("Main Street",) for g in guide.of(w) for p, _ in g.panels)
    lanes.assign(w)
    w = planned(w)
    meshes = [mesh.MeshBuilder() for _ in pipeline.tiles_for(w)]
    signs.build(w, pipeline.tiles_for(w), meshes)
    assert "guide0" in w.sheets
    low = min(np.asarray(pos)[:, 2].min() for m in meshes for (kind, _), items in m.parts.items() if kind == "guide0" for pos, *_ in items if abs(np.asarray(pos)[0, 0] - ahead.x) < 1)
    assert low > 8 + 5.2                                     # lorries pass below
    assert not guide.of(crossing())


def test_cut_beside_a_junction():
    r = Road("r", np.array([(0.0, 0), (200, 0)]), "secondary", 8.0, 2, False, connectors=[("a", 0.0), ("x", 0.5), ("b", 1.0)])
    a, b = split_road(r, [0.503])
    assert a.connectors[-1] == ("x", 1.0) and b.connectors[0] == ("x", 0.0) and len(a.connectors) == len(b.connectors) == 2
    a, b = split_road(r, [0.6])
    assert a.connectors[-1][0] == b.connectors[0][0] == "r#1"


def _flat(size):
    w = World.around(42.0, -88.0, size)
    n = round(size / 5) + 1
    w.dem_step, w.dem = 5.0, np.full((n, n), 8.0)
    return w


def _slant():
    """A side street that runs over a main one at 45 degrees."""
    w = _flat(400.0)
    w.roads = [Road("m", np.array([(-190.0, 0), (190, 0)]), "secondary", 11.0, 2, False, "Main Road", connectors=[("a", 0.0), ("x", 0.5), ("b", 1.0)]),
               Road("s", np.array([(-130.0, -130), (130, 130)]), "residential", 8.0, 2, False, "Side Street", connectors=[("c", 0.0), ("x", 0.5), ("d", 1.0)])]
    lanes.assign(w)
    return w


def test_slanted_crossing_keeps_its_signs():
    w = planned(_slant())
    p = props.place(w, None)
    signs_at = np.array([(x, y) for m, x, y, *_ in p.items if m == "prop_sign_road_01a"])
    assert len(signs_at) == 2 and (np.hypot(*signs_at.T) < 45).all(), signs_at


def test_kerbs_follow_the_turn():
    w = _slant()
    turns.clear(w)
    road = roads.carriageways(w)
    assert all(t.buffer(-0.45).within(road.buffer(0.05)) for t in w.turns)          # a car turning keeps its wheels on the road
    sharp = Building("h", box(6.5, 8, 20, 9.5), 6.0, 2, "house", True)
    w.buildings = [sharp]
    assert not roads.curves(w).intersects(sharp.poly.buffer(1.3))


def test_turning_lane_is_no_crossing():
    w = _flat(400.0)
    w.roads = [Road("m", np.array([(-190.0, 0), (-30, 0), (0, 0), (190, 0)]), "primary", 15.0, 4, False, "Main Road", connectors=[("a", 0.0), ("p", 160 / 380), ("x", 0.5), ("b", 1.0)]),
               Road("s", np.array([(0.0, -190), (0, 0), (0, 30), (0, 190)]), "secondary", 15.0, 4, False, "Side Road", connectors=[("c", 0.0), ("x", 0.5), ("q", 220 / 380), ("d", 1.0)]),
               Road("l", np.array([(0.0, 30), (-9, 9), (-30, 0)]), "primary", 4.0, 1, True, "", "link", connectors=[("q", 0.0), ("p", 1.0)])]
    w.features = [Feature(0, 0, "traffic_signals", {})]
    lanes.assign(w)
    found = {j.key: j for j in junctions.find(w)}
    assert found["x"].signals and not found["p"].signals and not found["q"].signals
    assert [a.control for k in "pq" for a in found[k].arms if a.road.subclass != "link"] == [""] * 4      # who drives on never stops there
    assert [a.control for a in found["p"].arms if a.road.subclass == "link"] == ["give_way"]
    turns.clear(w)
    w = planned(w)
    assert not any(len(p.interiors) for p in shapely.get_parts(w.layers["road"]) if p.geom_type == "Polygon")
    white = w.ground["mark_white"]
    assert white.intersection(box(-7, -7, 7, 7)).area < 0.1     # nothing painted across the middle


def test_nobody_crosses_the_main_street():
    w = planned(_slant())
    g = traffic.Graph(w)
    for a, b in traffic._crossings(g, w):
        assert not LineString((a, b)).intersects(LineString(w.roads[0].line))


def test_bays_in_the_photo():
    w = _flat(200.0)
    w.roads = [Road("s", np.array([(-60.0, 0), (60, 0)]), "service", 5.0, 1, False, connectors=[("a", 0.0), ("b", 1.0)])]
    w.buildings = [Building("f", box(-50, 14, 50, 26), 9.0, 3, "house", True)]
    img = np.full((400, 400, 3), (90, 130, 70), np.uint8)       # lawn, half a metre a pixel, north up
    cell = lambda x0, y0, x1, y1: (slice(int(200 - 2 * y1), int(200 - 2 * y0)), slice(int(200 + 2 * x0), int(200 + 2 * x1)))
    img[cell(-60, -3, 60, 3)] = (130, 130, 134)
    img[cell(-40, 0, 20, 9)] = (130, 130, 134)
    img[cell(-15, 3, -5, 9)] = (40, 60, 35)                     # a tree over some of the bays
    assert lots.fill(w, img) == 1
    x0, y0, x1, y1 = w.areas[0].poly.bounds
    assert abs(x0 + 40) < 2 and abs(x1 - 20) < 2 and y0 > -0.1 and 7 < y1 < 9.5
    w = planned(w)
    assert w.ground["parking"].area > 250
    w.buildings = [Building("f", box(-50, 14, -40, 24), 6.0, 2, "house", True)]
    w.areas = []
    assert not lots.fill(w, img)                                # a drive to a garage stays one


def test_bays_without_photo():
    asphalt, lawn, none = np.full((1, 10), 15000.0), np.full((1, 10), 40000.0), np.zeros((1, 10))
    assert lots.judge_laser(np.vstack((asphalt, lawn, none)), 30000.0).tolist() == [1, -1, 0]
    w = crossing()
    w.roads.append(Road("s", np.array([(100.0, 0), (100, 90)]), "service", 4.5, 1, False, connectors=[("q", 0.0), ("r", 1.0)]))
    w.buildings = [b for b in w.buildings if b.poly.centroid.y < 0] + [Building("flats", box(115, 20, 135, 85), 9.0, 3, "apartments", True)]
    y, x = np.mgrid[0:401, 0:401] - 199.5
    shine = np.where((np.abs(y) < 5) | (np.abs(x) < 4) | (np.abs(x - 100) < 9) & (y > 20) & (y < 80), 20000.0, 40000.0)
    assert 28000 < lots._limit(w, shine) < 32000
    assert lots._limit(w, np.full((401, 401), 30000.0)) is None        # streets as bright as lawn say nothing
    got = lots.look(w, None, (shine, 30000.0))
    assert sorted(side for *_, side in got) == [-1, 1] and all(abs(a - 20) < 3 and abs(b - 80) < 3 for _, a, b, _ in got)
    assert not lots.look(w, None)                               # neither photo nor laser: nothing is made up


def test_turn_lane_out_of_the_median():
    """Nobody counted the lanes west of the crossing. East of it there are two and one for turning left."""
    w = _flat(400.0)
    line = lambda *p: np.array(p, float)
    one = lambda i, p, cls, name, a, b, wide, tags=None: Road(i, line(*p), cls, wide, 1, True, name, tags=tags or {}, connectors=[(a, 0.0), (b, 1.0)])
    side = {"lanes": "2"}
    w.roads = [
        one("in", [(-190, 0), (0, 0)], "tertiary", "Central", "w0", "sw", 6.2), one("out", [(0, 12.3), (-190, 12.3)], "tertiary", "Central", "nw", "w1", 6.2),
        one("a", [(0, 0), (11, 0)], "secondary", "East Central", "sw", "se", 8.0), one("b", [(11, 0), (190, 0)], "secondary", "East Central", "se", "e0", 8.0),
        one("c", [(190, 12.3), (11, 12.3)], "secondary", "East Central", "e1", "ne", 12.0, {"lanes": "3", "turn:lanes": "left||"}),
        one("d", [(11, 12.3), (0, 12.3)], "secondary", "East Central", "ne", "nw", 8.0),
        one("s1", [(0, 190), (0, 12.3)], "secondary", "Wilke", "n0", "nw", 8.0, side), one("s2", [(0, 12.3), (0, 0)], "secondary", "Wilke", "nw", "sw", 8.0, side),
        one("s3", [(0, 0), (0, -190)], "secondary", "Wilke", "sw", "s0", 8.0, side), one("n1", [(11, -190), (11, 0)], "secondary", "Wilke", "s1", "se", 8.0, side),
        one("n2", [(11, 0), (11, 12.3)], "secondary", "Wilke", "se", "ne", 8.0, side), one("n3", [(11, 12.3), (11, 190)], "secondary", "Wilke", "ne", "n1", 8.0, side)]
    lanes.assign(w)
    near = [r for r in w.roads if r.name == "Central" and abs(r.line).max() < 100]
    far = [r for r in w.roads if r.name == "Central" and abs(r.line).max() > 180]
    assert sorted((r.layout.forward, r.layout.turns[0]) for r in near) == [(2, ()), (3, (("left",), (), ()))]
    assert len(far) == 2 and all(r.layout.forward == 1 for r in far)      # further away it stays as it was
    planned(w)
    road = w.layers["road"]
    assert not road.contains(Point(-50, 7.2)) and road.contains(Point(-50, 4.0)) and road.contains(Point(-6, 7.2))        # the turn lane, and what is left of the slab


def test_no_loose_kerbs():
    """A car park that misses the street by a hand's breadth left a kerb with asphalt on both sides. A real island stays."""
    left = np.array([box(0, 0, 0.2, 30), box(10, 0, 12, 30), box(20, 0, 20.3, 30).union(box(20, 0, 40, 5))], object)
    low = box(-20, -20, 60, 50).difference(shapely.union_all(left))
    got = ground._ribbons(left, low)
    assert got.contains(box(0.05, 1, 0.15, 29)) and got.contains(box(20.05, 6, 20.25, 29)) and not got.intersects(box(10.1, 0.1, 11.9, 29)) and got.area < 15
    assert ground._ribbons(left[:1], box(-20, 0, 0, 30)) is None                            # lawn on the other side: a kerb belongs there


def _railroad():
    """Two tracks from west to east over a street, with a station nobody mapped platforms for."""
    w = _flat(400.0)
    way = lambda i, p, cls, wide, name="": Road(i, np.array(p, float), cls, wide, 1, False, name, connectors=[(i + "a", 0.0), (i + "b", 1.0)])
    w.roads = [way("s", [(0, -190), (0, 190)], "secondary", 8.0, "Main Street"), way("t", [(-190, 60), (190, 60)], "residential", 7.0, "Side Street")]
    w.rails = [way("r1", [(-190, 0), (190, 0)], "rail", 4.4), way("r2", [(-190, 4.5), (190, 4.5)], "rail", 4.4)]
    w.stations = [(70.0, 12.0, "Testville")]
    lanes.assign(w)
    rail._missing(w)
    rail.join(w)
    return w


def test_railroad_crossing():
    w = _railroad()
    got = rail.stops(w)
    assert sorted(way for _, _, way, _ in got) == [-1, 1] and {r.name for r, *_ in got} == {"Main Street"}
    assert all(not 185 < at < 199 for _, at, _, _ in got)                                    # before the rails, never between them
    planned(w)
    s = w.strata
    at = lambda x, y: {p.material for p in s.patches if p.geom.distance(Point(x, y)) < 1.2}
    assert at(0, 0) >= {"concrete", "rail"} and "gravel" not in at(0, 0) and "gravel" in at(-60, 0)      # slabs in the street, ballast beside it
    height = s.z(np.array([0.0, 0.0, 0.0]), np.array([-8.0, 2.2, 12.0]))
    assert np.ptp(height) < 0.12                                                             # no bump for cars
    assert len(rail.posts(w, signs.Ground(w))) == 2
    g = traffic.Graph(w)
    assert not [p for p in g.xy if abs(p[0]) < 5 and -3 < p[1] < 8] and g.slow                                                                 # nobody waits on the tracks, all slow down


def test_platforms():
    w = _railroad()
    assert len(w.platforms) == 2 and all(tall for _, tall in w.platforms)
    planned(w)
    for p, _ in w.platforms:
        c = p.centroid
        rise = w.strata.z(np.array([c.x]), np.array([c.y]))[0] - w.strata.z(np.array([c.x]), np.array([-25.0]))[0]
        assert 0.15 < rise < 0.7 and p.distance(LineString(w.rails[0].line)) > 1.6
        assert w.layers["sidewalk"].contains(c)                                              # people may stand there
    assert {name for _, name, _ in rail.boards(w)} == {"Testville"}


def test_wide_car_park_without_photo():
    w = crossing()
    w.roads.append(Road("s", np.array([(100.0, 0), (100, 90)]), "service", 4.5, 1, False, connectors=[("q", 0.0), ("r", 1.0)]))
    w.buildings = [b for b in w.buildings if b.poly.centroid.y < 0] + [Building("hall", box(118, 20, 140, 85), 9.0, 3, "civic", True)]
    y, x = np.mgrid[0:401, 0:401] - 199.5
    shine = np.where((np.abs(y) < 5) | (np.abs(x) < 4) | (x > 84) & (x < 112) & (y > 20) & (y < 80), 20000.0, 40000.0)
    keep, lots._laser = lots._laser, lambda *a: (shine, 30000.0)
    try:
        assert lots.fill(w, None)
    finally:
        lots._laser = keep
    own = shapely.union_all([a.poly for a in w.areas if a.cls == "parking"])
    real = box(84, 20, 112, 80)
    assert own.intersection(real).area > 0.9 * real.area and own.difference(real).area < 0.1 * real.area      # up to its far edge, not only beside the road


def test_forecourt_beside_yards():
    def ground_at(zone):
        w = crossing()
        w.roads.append(Road("s", np.array([(60.0, 0), (60, 30), (90, 30)]), "service", 4.5, 1, False, connectors=[("q", 0.0), ("r", 1.0)]))
        w.buildings = [b for b in w.buildings if not (b.poly.centroid.x > 0 and b.poly.centroid.y > 0)] + \
            [Building(f"n{x}", box(x, 60, x + 12, 72), 6.0, 2, "house", True) for x in (20, 60, 100, 140)] + [Building("shop", box(62, 42, 90, 54), 4.0, 1, "commercial", True)]
        w.areas = [Area(box(52, 8, 100, 56), "retail")] if zone else []
        s = planned(w).strata
        return s.patches[s.label(np.array([75.0]), np.array([36.5]))[0]].material
    assert ground_at(True) in ("lot", "parking") and ground_at(False) not in ("lot", "parking")


def test_nobody_drives_against_the_traffic():
    """A ramp that leaves the map leads nowhere: it stays empty, and the motorway keeps its directions."""
    w = _flat(800.0)
    road = lambda name, line, at, **more: Road(name, np.array(line, float), "motorway", 11.0, 3, True, connectors=at, **more)
    w.roads = [road("e", [(-399, -40), (0, -40), (399, -40)], [("a", 0.0), ("x", 0.5), ("b", 1.0)]),
               road("w", [(399, 60), (0, 60), (-399, 60)], [("c", 0.0), ("d", 1.0)]),
               road("ramp", [(0, -40), (80, -90), (150, -399)], [("x", 0.0), ("y", 1.0)], subclass="link")]
    lanes.assign(w)
    g = traffic.Graph(w)
    inner = [l for l in g.links if abs(g.xy[[l.a, l.b]][:, 0]).max() < 350]
    assert len(inner) > 20 and not any(l.forward and l.backward for l in inner)
    assert {l.road.id for l in g.links} == {"e", "w"}


def test_no_car_park_on_the_motorway():
    w = _flat(400.0)
    w.roads = [Road("m", np.array([(0.0, -199), (0, 199)]), "motorway", 14.0, 3, True, connectors=[("a", 0.0), ("b", 1.0)]),
               Road("s", np.array([(90.0, -199), (90, 199)]), "service", 5.0, 1, False, connectors=[("c", 0.0), ("d", 1.0)])]
    w.areas = [Area(box(-199, -199, 199, 199), "commercial")]
    w.buildings = [Building("f", box(110, -50, 160, 50), 9.0, 3, "commercial", True)]
    w = planned(w)
    beside = LineString(w.roads[0].line).buffer(20)
    assert w.ground["lot"].area > 1000 and w.ground["lot"].union(w.ground["parking"]).intersection(beside).area < 1


def test_photo_is_not_stretched():
    ask = aerial._arcgis("u", "", (0, 60, 1, 61), 10, 20)
    assert "imageSR=3857" in ask and "bboxSR=4326" in ask


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            test()
            print("ok", name, f"{time.time() - t:.1f}s")
