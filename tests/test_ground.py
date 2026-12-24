"""Ground checks on a small synthetic town. No network: python tests/test_ground.py"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import decals, ground, lanes, pipeline, roads, terrain, textures, world  # noqa: E402
from rw2gta.world import Area, Building, Feature, Road, World  # noqa: E402

HALF = 200.0


def town(lat=46.0, lon=-123.0) -> World:
    """A hillside with a crossroads, a river under a bridge, a pond on the hill, houses and a car park."""
    w = World.around(lat, lon, 2 * HALF)
    w.dem_step = 5.0
    y, x = np.mgrid[-HALF:HALF + 1:5.0, -HALF:HALF + 1:5.0]
    w.dem = 8 + 0.06 * (x + HALF) + 3 * np.sin(y / 40)
    w.water = shapely.union(box(-110, -HALF, -70, HALF), Point(150, 150).buffer(20))
    w.lakes = [(Point(150, 150).buffer(20), 30.0)]

    def road(i, pts, cls, width, connectors, **kw):
        w.roads.append(Road(i, np.array(pts, float), cls, width, 2, False, connectors=connectors, **kw))

    road("west", [(-200, 0), (-120, 0)], "secondary", 11.0, [("a", 0.0), ("b", 1.0)])
    road("bridge", [(-120, 0), (-60, 0)], "secondary", 11.0, [("b", 0.0), ("c", 1.0)], bridge=True, level=1)
    road("east", [(-60, 0), (0, 0), (200, 0)], "secondary", 11.0, [("c", 0.0), ("x", 60 / 260), ("d", 1.0)])
    road("north", [(0, 0), (0, 200)], "residential", 8.0, [("x", 0.0), ("e", 1.0)])
    road("south", [(0, 0), (10, -100), (0, -200)], "tertiary", 9.5, [("x", 0.0), ("f", 1.0)])
    road("aisle", [(60, -40), (120, -40)], "service", 6.0, [], subclass="parking_aisle")
    for i, (px, py) in enumerate([(20, 40), (20, 80), (20, 120), (-35, 40), (-35, 80)]):
        w.buildings.append(Building(f"h{i}", box(px, py, px + 12, py + 10), 6.0, 2, "house", True))
    w.areas = [Area(box(50, -60, 130, -20), "parking"), Area(box(-HALF, 0, HALF, HALF), "residential")]
    w.features = [Feature(4, 4, "traffic_signals")]
    return w


W = town()
TILES = pipeline.tiles_for(W)
MESHES = ground.build(W, TILES)


def parts():
    for tile, mb in zip(TILES, MESHES):
        for mat, col, pos, uv, nrm, _, tris in mb.merged():
            yield tile, mat, col, pos, uv, nrm, tris


def face_normals(pos, tris):
    p = pos[tris]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def test_finite():
    for _, mat, _, pos, uv, nrm, _ in parts():
        assert np.isfinite(pos).all() and np.isfinite(uv).all() and np.isfinite(nrm).all(), mat


def test_winding_matches_normals():
    for _, mat, _, pos, _, nrm, tris in parts():
        f = face_normals(pos, tris)
        size = np.linalg.norm(f, axis=1)
        k = size > 0.02
        agree = np.einsum("ij,ij->i", f[k], nrm[tris[k]].sum(1)) / size[k]
        assert (agree > 0).mean() > 0.995, (mat, agree.min())


def test_covers_every_tile_once():
    for tile, mb in zip(TILES, MESHES):
        area = 0.0
        for mat, _, pos, _, _, _, tris in mb.merged():
            inside = shapely.contains_xy(tile.buffer(0.01), *pos[tris].mean(1)[:, :2].T)
            if mat not in ("curb", "wall", "water", "bridge", "steel", "planks") and mat[:2] not in ("y_", "b_"):
                f = face_normals(pos, tris)[inside] / 2
                low = pos[tris][inside].mean(1)
                deck = shapely.contains_xy(W.strata.decks[0].outline, low[:, 0], low[:, 1])
                on_deck = deck & (low[:, 2] > W.strata.decks[0].z(low[:, 0], low[:, 1]) - 0.3)
                area += f[~on_deck, 2].sum()
        assert abs(area - tile.area) < 0.002 * tile.area, (area, tile.area)


def test_no_cracks():
    """Every edge of the collision surface has a partner, except round the outside and the bridge."""
    def key(p):
        return tuple(np.round(p * 50).astype(int))
    seen = Counter()
    deck = W.strata.decks[0].outline.buffer(1)
    for _, mat, col, pos, _, _, tris in parts():
        if col is None or mat in ("bridge", "steel", "planks") or mat[:2] in ("y_", "b_"):
            continue
        for t in tris:
            c = [key(pos[i]) for i in t]
            for a, b in zip(c, c[1:] + c[:1]):
                if a != b:
                    seen[a, b] += 1
    loose = [a for (a, b), n in seen.items() if seen[b, a] == 0
             and max(abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1])) < 50 * (HALF - 0.5)
             and not deck.contains(Point(a[0] / 50, a[1] / 50))]
    assert len(loose) < 0.01 * len(seen), (len(loose), len(seen))


def test_road_slopes():
    for r in W.roads:
        if r.drivable:
            s = np.abs(np.diff(r.z)) / np.diff(roads.stations(r.line))
            assert s.max() < 0.21, (r.id, s.max())
    r = next(r for r in W.roads if r.id == "north")                # level across
    side = roads.offset(r.line, 3.0)[3:-3]
    assert np.abs(W.surface(*side.T) - (r.z[3:-3] - ground.CURB)).max() < 0.12


def test_markings_on_roads():
    road = W.layers["road"].buffer(0.05)
    for name in ("mark_yellow", "mark_white", "zebra"):
        assert W.layers[name].area > 1, name
        assert W.layers[name].difference(road).area < 0.05, name
    assert not W.layers["mark_yellow"].intersects(Point(0, 0).buffer(5))      # junction stays clear
    assert "mark_yellow" not in ground.plan(town(48.0, 11.0), TILES).w.layers  # white centre lines in Europe


def test_pads_are_flat():
    for b in W.buildings:
        z = W.height(*shapely.get_coordinates(b.poly.segmentize(2)).T)
        assert np.ptp(z) < 0.35, (b.id, np.ptp(z))


def test_bridge_and_water():
    r = next(r for r in W.roads if r.id == "bridge")
    assert r.z.min() > 1.5 and W.height(-90, 0) < -1               # deck above, river bed below the sea level
    pos = np.concatenate([p for _, mat, _, p, *_ in parts() if mat == "water"])
    assert np.allclose(pos[:, 2], 30.0) and W.height(150, 150) < 29.7


def test_people_layer_is_off_the_road():
    assert W.layers["sidewalk"].area > 100 and W.layers["sidewalk"].intersection(W.layers["road"]).area < 1


def test_parks_pools_and_lanes():
    w = town()
    w.areas += [Area(box(30, 70, 95, 110), "pitch", "soccer"), Area(box(100, 70, 128, 85), "pitch", "basketball"),
                Area(box(-60, 120, -36, 131), "pitch", "tennis"), Area(box(100, 95, 125, 115), "playground"),
                Area(box(120, -150, 180, -90), "pitch", "baseball")]
    w.pools = [box(50, 150, 60, 155)]
    w.water = w.water.union(w.pools[0])
    w.lakes.append((w.pools[0], None))
    w.roads.append(Road("half", np.array([(-190.0, 60), (-150, 60)]), "secondary", 8.25, 2, True, "Main"))
    w.roads[2].name = "Main"
    w.roads[2].tags = {"lanes": "4"}
    lanes.assign(w)
    assert w.roads[2].layout.known and abs(w.roads[2].width - 15.6) < 0.01 and w.roads[0].width == 11.0
    assert len([1 for at, _, c in roads.lane_plan(w.roads[2], True) if c == "mark_white" and abs(at) < 7]) == 2
    got = {}
    for mb in ground.build(w, pipeline.tiles_for(w)):
        for mat, _, pos, uv, _, _, tris in mb.merged():
            assert np.isfinite(pos).all() and np.isfinite(uv).all()
            got.setdefault(mat, []).append(pos)
    assert {"chalk", "bark", "dirt", "pool", "court_blue", "court_green", "b_t_red", "b_t_white"} <= set(got)
    assert len(w.gear) == 2 + 2 + 1 + 1 + 1 + 1               # goals, hoops, net and its fence, playground, backstop
    assert 0.7 < w.surface(55, 160) - w.height(55, 152.5) < 2.0


def test_edge_reaches_sea_floor():
    low = np.concatenate([p for _, _, _, p, *_ in parts()])
    outside = low[(np.abs(low[:, :2]) > HALF + 20).any(1)]
    assert outside[:, 2].min() < -15


def test_surface_follows_mesh():
    for _, mat, _, pos, *_ in parts():
        if mat in ("grass", "road", "sidewalk"):
            k = (np.abs(pos[:, :2]) < HALF - 1).all(1)
            c = pos[k]
            steps = shapely.union(W.strata.decks[0].outline, W.water).buffer(1)   # two heights along their borders
            far = ~shapely.contains_xy(steps, c[:, 0], c[:, 1])
            d = np.abs(W.surface(c[far, 0], c[far, 1]) - c[far, 2])
            assert (d < 0.16).all(), (mat, d.max())


def test_materials_meet_neatly():
    """A cobbled street between asphalt ones: a course of setts lies on the border, straight and flush, and the outline has no jags."""
    w = town()
    next(r for r in w.roads if r.id == "north").surface = "sett"
    tiles = pipeline.tiles_for(w)
    meshes = ground.build(w, tiles)
    stone = w.ground["cobble"]
    assert 800 < stone.area < 2200, stone.area
    assert len(shapely.get_coordinates(stone)) < 160, "a jagged outline"
    decals.build(w, tiles, meshes)
    rows = [pos.reshape(-1, 4, 3) for mb in meshes for mat, _, pos, *_ in mb.merged() if mat == "d_course"]
    assert rows
    quads = np.concatenate(rows)
    off = shapely.distance(shapely.points(quads.mean(1)[:, :2]), shapely.union_all([g.boundary for m, g in w.ground.items() if m in ("cobble", "paving")]))
    assert off.max() < 0.1, off.max()
    high = quads[..., 2] - w.surface(*quads[..., :2].reshape(-1, 2).T).reshape(-1, 4)
    assert (high > 0).all() and high.max() < 0.05, (high.min(), high.max())
    joint = decals.PICTURES["d_seam"](np.random.default_rng(1))[..., 3]
    assert np.ptp(np.argmax(joint[:, 40:-40], axis=0)) <= 12, "a wavy joint looks like a crack"


def test_empty_places():
    for strip in ("roads buildings areas features", "buildings", "roads", "water"):
        w = town()
        for name in strip.split():
            setattr(w, name, Polygon() if name == "water" else [])
        if strip == "water":
            w.lakes = []
        assert sum(m.triangle_count for m in ground.build(w, TILES)) > 500, strip


def test_somewhere_to_arrive():
    """A village without cars, and wild land without any way."""
    w = town()
    for r in w.roads:
        r.cls = "pedestrian"
    ground.build(w, pipeline.tiles_for(w))
    assert np.isfinite(pipeline.spawn_point(w)).all()
    w.roads, w.water = [], shapely.union(w.water, Point(0, 0).buffer(50))
    x, y, z = pipeline.spawn_point(w)
    assert 49 < np.hypot(x - 6300, y + 1500) < 60


def test_textures_tile():
    for name in textures.GROUND:
        t = textures.ground_texture(name).astype(float)
        assert t.shape[0] in (256, 512, 1024) and t.shape[2] == 3
        seam = np.abs(t[0] - t[-1]).mean()
        assert seam <= 1.3 * np.abs(np.diff(t, axis=0)).mean((1, 2)).max(), (name, seam)


def test_split_road_keeps_connectors():
    r = Road("r", np.array([(0.0, 0), (100, 0)]), "residential", 8, 2, False, connectors=[("a", 0.0), ("m", 0.5), ("z", 1.0)])
    a, b = terrain.split_road(r, [0.25])
    assert np.allclose(a.line[-1], (25, 0)) and a.connectors[-1][0] == b.connectors[0][0]
    assert dict(b.connectors)["m"] == (0.5 - 0.25) / 0.75


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print(sum(m.triangle_count for m in MESHES), "triangles")
