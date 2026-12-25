"""Climate, satellite pictures, measured trees and yards. No network: python tests/test_nature.py"""
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rw2gta import climate, drylands, gardens, grass, ground, nature, parcels, pipeline, props, raster, satellite, traffic, world  # noqa: E402
import test_ground as base  # noqa: E402

TOWNS = {"Chicago": (42.06, -87.98, "cold"), "Paris": (48.85, 2.35, "mild"), "Abu Dhabi": (24.47, 54.37, "desert"), "Manaus": (-3.1, -60.02, "jungle"),
         "Longyearbyen": (78.22, 15.65, "tundra"), "McMurdo": (-77.85, 166.67, "ice"), "Oymyakon": (63.46, 142.79, "taiga"), "Lagos": (6.45, 3.39, "savanna")}


def tiff(data: np.ndarray, tile: int, corner, step, predictor=1) -> bytes:
    """A tiled, deflated GeoTIFF as small as `raster.Tiff` understands it."""
    h, w = data.shape
    blocks = []
    for i in range(0, h, tile):
        for j in range(0, w, tile):
            t = np.zeros((tile, tile), data.dtype)
            part = data[i:i + tile, j:j + tile]
            t[:part.shape[0], :part.shape[1]] = part
            if predictor == 3:
                b = t.astype(">f4").view("u1").reshape(tile, tile, 4).transpose(0, 2, 1).reshape(tile, -1)
                raw = np.diff(b, axis=1, prepend=np.zeros((tile, 1), "u1")).astype("u1").tobytes()
            else:
                raw = t.tobytes()
            blocks.append(zlib.compress(raw))
    bits, kind = data.dtype.itemsize * 8, 3 if data.dtype.kind == "f" else 1
    n = len(blocks)
    fields = [(256, 3, (w,)), (257, 3, (h,)), (258, 3, (bits,)), (259, 3, (8,)), (317, 3, (predictor,)), (322, 3, (tile,)), (323, 3, (tile,)), (324, 4, (0,) * n),
              (325, 4, tuple(map(len, blocks))), (339, 3, (kind,)), (33550, 12, (*step, 0.0)), (33922, 12, (0.0, 0.0, 0.0, *corner, 0.0))]
    code = {3: "H", 4: "I", 12: "d"}
    extra = 8 + 2 + 12 * len(fields) + 4
    start = extra + sum(len(v) * struct.calcsize(code[k]) for _, k, v in fields if len(v) * struct.calcsize(code[k]) > 4)
    offsets = tuple(int(v) for v in start + np.concatenate(([0], np.cumsum([len(b) for b in blocks])[:-1])))
    head, tail = b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", len(fields)), b""
    for tag, k, v in fields:
        v = offsets if tag == 324 else v
        body = struct.pack(f"<{len(v)}{code[k]}", *v)
        head += struct.pack("<HHI", tag, k, len(v))
        if len(body) > 4:
            head += struct.pack("<I", extra + len(tail))
            tail += body
        else:
            head += body.ljust(4, b"\0")
    return head + struct.pack("<I", 0) + tail + b"".join(blocks)


def test_tiff_reader():
    rng = np.random.default_rng(1)
    for data, predictor in ((rng.integers(0, 30, (90, 130), "u1"), 1), (rng.normal(500, 90, (90, 130)).astype("<f4"), 3)):
        whole = tiff(data, 64, (10.0, 50.0), (0.1, 0.1), predictor)
        real, raster.overture._get = raster.overture._get, lambda url, r=None, about=None: whole[r[0]:r[1] + 1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t = raster.Tiff("x", Path(tmp))
                assert (t.width, t.height, t.corner) == (130, 90, (10.0, 50.0))
                assert np.array_equal(t.window(50, 40, 128, 88), data[40:88, 50:128])
                assert t.window(-5, -5, 3, 3)[:5].sum() == 0
        finally:
            raster.overture._get = real


def test_climates():
    for name, (lat, lon, group) in TOWNS.items():
        assert climate.at(lat, lon).group == group, name
    assert climate.at(46.02, 7.749, 1600).group == "taiga" and climate.at(42.06, -87.98, 0, "winter").winter
    assert not climate.at(-3.1, -60.02, 0, "winter").winter
    models = set(props.MODELS)
    for group in climate.LOOKS:
        c = climate.Climate(group=group)
        for height in (0, 1000, 3000):
            assert set(sum(climate.palette(c, height).values(), [])) <= models, group
    assert set(sum(climate.GENUS.values(), [])) <= models


def test_palms_are_rare_in_delhi():
    p = climate.palette(climate.at(28.656, 77.23))
    for use in ("street", "yard", "park", "forest"):
        assert sum("palm" in m for m in p[use]) / len(p[use]) < 0.1, use


def test_snow_whitens_the_ground():
    c = climate.at(42.06, -87.98, 0, "winter")
    for name in ("grass", "forest", "gravel"):
        assert pipeline.make_texture(name, c).mean() > 170 > pipeline.make_texture(name).mean(), name
    assert pipeline.make_texture("road", c).mean() < 120
    for name in ("road", "sidewalk", "grass"):               # a veil, not white spots
        extra = pipeline.make_texture(name, c).mean(2)
        assert (extra > 1.6 * np.median(extra)).mean() < 0.01, name


def town(**kw):
    """The test town with a wood behind the houses that is only in the satellite pictures."""
    w = base.town(**kw)
    s = np.arange(-200, 200) + 0.5
    x, y = np.meshgrid(s, s[::-1])
    wood = ((x > 60) & (x < 180) & (y > -190) & (y < -90)) * 12 + (np.hypot(x - 45, y - 60) < 4) * 9
    w.canopy = raster.Picture(wood.astype("u1"), lambda x: x + 200, lambda y: 200 - y)
    w.landcover = raster.Picture(np.where(wood > 0, 10, np.where(x < -120, 60, 30)).astype("u1"), lambda x: x + 200, lambda y: 200 - y)
    return w


def test_measured_trees():
    w = town()
    ground.build(w, pipeline.tiles_for(w))
    p = props.place(w, traffic.Graph(w))
    trees = np.array([(i[1], i[2], props.MODELS[i[0]].height * i[4]) for i in p.items if props.MODELS[i[0]].kind == "tree"])
    wood = shapely.contains_xy(box(55, -195, 185, -85), *trees[:, :2].T)
    assert wood.sum() > 60 and (~wood).sum() < 8, (wood.sum(), (~wood).sum())       # nothing is invented elsewhere
    lone = trees[np.hypot(trees[:, 0] - 45, trees[:, 1] - 60) < 8]
    assert len(lone) == 1, lone                              # one crown, one tree
    assert abs(np.median(trees[wood, 2]) - 14) < 3
    assert "forest" in w.ground and w.ground["forest"].intersection(box(60, -190, 180, -90)).area > 6000
    few = nature.crowns(w, 30)
    assert 0 < len(few) <= 30


def test_desert_has_no_lawns():
    w = town(lat=24.47, lon=54.37)
    ground.build(w, pipeline.tiles_for(w))
    assert w.climate.group == "desert" and w.ground["desert"].area > 5 * sum(w.ground[k].area for k in ("grass",) if k in w.ground)


def test_yards():
    w = town()
    w.barriers = [(shapely.LineString([(100, 40), (140, 40)]), "hedge", {}), (shapely.LineString([(100, 60), (100, 90)]), "fence", {"fence_type": "chain_link"})]
    meshes = ground.build(w, pipeline.tiles_for(w))
    kinds = {k for _, k, *_ in w.fences}
    assert {"hedge", "chain"} <= kinds and len(w.fences) > 4
    made = shapely.union_all([f[0] for f in w.fences])
    solid = shapely.union_all([w.layers["road"], w.layers["sidewalk"], *(b.poly for b in w.buildings)])
    assert made.intersection(solid).length < 0.5
    mats = {m for mb in meshes for m, _ in mb.parts}
    assert "y_hedge" in mats
    p = props.place(w, traffic.Graph(w))
    assert all(shapely.distance(made, shapely.Point(i[1], i[2])) > 0.4 for i in p.items if props.MODELS[i[0]].kind == "tree")


def test_towers_are_no_hills():
    """A coarse survey with a tower district: the dunes go, a real hill stays."""
    w = world.World.around(24.5, 54.37, 700)
    w.dem_step = 5.0
    n = int(2 * w.half_w / 5) + 2
    w.dem = np.zeros((n, n))
    x, y = w.grid_points()
    plots = [(i, j) for i in range(-300, -60, 90) for j in range(-300, 301, 90)]
    w.buildings = [world.Building("t", box(i, j, i + 25, j + 25), 80.0, 25, "office", True) for i, j in plots]
    dunes = sum(25 * np.exp(-((x - i - 12) ** 2 + (y - j - 12) ** 2) / 1200) for i, j in plots)
    hill = 40 * np.exp(-((x - 200) ** 2 + y ** 2) / 9000)
    found = world._without_towers(w, dunes + hill)
    west = x < -80
    left = (found - hill)[west]
    assert left.std() < 0.55 * dunes[west].std() and left.max() < 0.6 * dunes.max()
    assert np.abs(found - hill)[x > 100].max() < 2.5
    assert world.is_coarse({"srtm", "eudem"}) and not world.is_coarse({"ned13", "srtm", "gmted"})


def test_downtown_without_a_gap():
    """Towers wall to wall lift the whole survey: the open land around shows where the ground is. A hill under low houses stays."""
    class Fake:
        def __init__(self, f):
            self.value = self.smooth = f
    town_ = lambda x, y: (np.abs(x) < 400) & (np.abs(y) < 400)
    lift = lambda x, y: 60 / (1 + np.exp((np.maximum(np.abs(x), np.abs(y)) - 380) / 15)) * (1 + 0.3 * np.sin(x / 17) * np.sin(y / 23))
    hill = lambda x, y: 50 * np.exp(-(x ** 2 + y ** 2) / 40000)
    real = raster.dem30, raster.cover
    try:
        for tall, survey, truth, limit in ((120.0, lift, lambda x, y: 0 * x, 13), (9.0, hill, hill, 7)):
            w = world.World.around(22.28, 114.15, 700)
            w.dem_step = 5.0
            w.dem = np.zeros((int(2 * w.half_w / 5) + 2,) * 2)
            x, y = w.grid_points()
            w.buildings = [world.Building("t", box(i, j, i + 32, j + 32), tall, 3, "office", True) for i in range(-350, 340, 45) for j in range(-350, 340, 45)]
            raster.dem30 = lambda w, cache: Fake(survey)
            raster.cover = lambda w, cache: Fake(lambda x, y: np.where(town_(x, y), 50, 30))
            made = world._without_towers(w, survey(x, y), Path("."))
            assert np.abs(made - truth(x, y)).max() < limit, (tall, np.abs(made - truth(x, y)).max())
    finally:
        raster.dem30, raster.cover = real


def test_thick_trunks_keep_off_pavements():
    w = town()
    ground.build(w, pipeline.tiles_for(w))
    p = props.Placer(w)
    kerb = w.layers["sidewalk"].buffer(0.9).exterior if w.layers["sidewalk"].geom_type == "Polygon" else shapely.get_parts(w.layers["sidewalk"])[0].buffer(0.9).exterior
    spots = [kerb.interpolate(d) for d in range(0, int(kerb.length), 7)]
    assert not any(p.roomy("prop_tree_eng_oak_01", q.x, q.y) for q in spots)
    assert all(p.roomy("prop_tree_maple_02", q.x, q.y) for q in spots)


def test_no_trees_in_the_arctic():
    w = town(lat=78.22, lon=15.65)
    ground.build(w, pipeline.tiles_for(w))
    assert w.climate.treeless and not any("hedge" in k for _, k, *_ in w.fences)
    assert not [i for i in props.place(w, traffic.Graph(w)).items if props.MODELS[i[0]].kind == "tree"]


def corners(poly):
    """Inner angles in degrees."""
    c = shapely.get_coordinates(poly.exterior)[:-1]
    a, b = np.roll(c, 1, 0) - c, np.roll(c, -1, 0) - c
    return np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))


def lay_out(w):
    ground.build(w, pipeline.tiles_for(w))
    homes = [p for p in w.building_plans[1] if p.kind == "house"]
    solid = shapely.union_all([w.layers["road"], w.layers["sidewalk"]])
    return homes, gardens.yards(w, homes, w.extent.difference(solid), solid, solid)


def test_invented_yards_are_square():
    homes, found = lay_out(town())
    backs = [b for _, b, _ in found if b is not None]
    assert len(backs) > 0.6 * len(homes)
    for (site, back, _), p in zip(found, homes):
        if back is not None:
            whole = back.union(p.b.poly.buffer(0.01, join_style="mitre")).intersection(site.rect(-90, site.start, 90, 90))
            assert corners(shapely.minimum_rotated_rectangle(whole)).min() > 89 and whole.area > 0.85 * shapely.minimum_rotated_rectangle(whole).area      # no wedges
            assert back.distance(p.b.poly) < 0.1
    assert sum(a.intersection(b).area for i, a in enumerate(backs) for b in backs[:i]) < 5     # nobody shares a yard


def test_corner_lot():
    """The house on the corner stands across its neighbours: the case that once gave a wedge out in the grass."""
    a, b = np.array((10.0, 0)), np.array((0.0, 0))
    house = shapely.box(0, -9, 10, 0)
    site = gardens.Site(house, a, b)
    wall = shapely.get_coordinates(shapely.segmentize(shapely.box(0, -29, 10, -19).exterior, 1.0))
    walk = np.column_stack((np.full(60, -4.0), np.linspace(-40, 20, 60)))
    left, right, end = gardens._largest(site, walk, wall, 8.0, 20.0)
    assert (round(float(left), 1), round(right, 1), round(end, 1)) == (-13.0, 9.0, 14.0), (left, right, end)      # half of the ten metres to the neighbour
    side = site.beside(1)
    assert np.allclose(side.n, -site.u) and abs(side.depth - 10) < 1e-6 and abs(side.s1 - side.s0 - 9) < 1e-6


def test_real_lots():
    house, other = shapely.box(4, 4, 12, 12), shapely.box(24, 4, 32, 12)
    land = [house, shapely.box(0, 0, 18, 40).difference(house), shapely.box(18, 0, 40, 30), shapely.box(18, 30, 40, 36), shapely.box(-10, -8, 60, 0), shapely.box(0, 40, 200, 300)]
    (a, n), (b, m), (c, k) = parcels.lots(land, [house, other, shapely.box(300, 0, 310, 9)], shapely.box(-10, -8, 60, 0))
    assert n == m == 1 and abs(a.area - 720) < 2 and abs(b.area - 22 * 36) < 2      # the garden and the strip behind; not the street, not the field
    assert c is None and k == 0
    tile = b'{"type": "FeatureCollection", "exceededTransferLimit": true, "features": [{"geometry": {"type": "Polygon", "coordinates": [[[0,0],[1,0],[1,1],[0,0]]]}}]}'
    got, more = parcels.read(tile, 0)
    assert len(got) == 1 and more
    w = town(lat=41.9, lon=-87.8)
    w.country = "US"
    assert parcels.sources(w) == []                          # until the American registers were tried
    for lat, lon, name in ((48.85, 2.35, "FR"), (-33.9, 151.2, "AU")):
        w = town(lat=lat, lon=lon)
        w.country = name
        assert len(parcels.sources(w)) == (name == "FR")


def test_far_shapes():
    for name, (_, make) in nature.SHAPES.items():
        for seed in range(5):
            v, t, n = make(np.random.default_rng(seed))
            assert len(t) <= 100 and 0.8 < v[:, 2].max() <= 1.2 and t.max() < len(v) == len(n), name
            if name in ("fir", "snowy", "shrub", "cactus"):  # closed shapes: faces look outwards
                a, b, c = v[t].transpose(1, 0, 2)
                assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), n[t].mean(1)) > 0).mean() > 0.93, name
    known = {"prop_palm_fan_03_c": "fan", "prop_palm_med_01b": "palm", "prop_tree_oak_01": "crown", "prop_tree_pine_01": "fir", "prop_cactus_01e": "cactus"}
    assert all(nature._shape(props.MODELS[m].kind, m) == k for m, k in known.items())


REGIONS = {(32.29, -111.03): "Sonoran desert", (35.01, -115.47): "Mojave desert", (30.31, -104.02): "Chihuahuan desert", (39.5, -117.07): "sagebrush steppe",
           (-22.91, -68.2): "Atacama and Altiplano", (31.08, -4.01): "Sahara and Arabia", (13.51, 2.11): "Sahel", (-25.24, 130.98): "Australian outback",
           (-24.0, 21.9): "Kalahari and Karoo", (37.02, -2.43): "Mediterranean scrub", (43.57, 104.43): "deserts of Central Asia", (26.91, 70.91): "Thar desert",
           (34.08, -118.7): "chaparral", (-2.33, 34.83): "savanna", (48.85, 2.35): None, (13.75, 100.5): None, (25.77, -80.19): None, (42.06, -87.98): None}


def test_every_dry_region_has_its_plants():
    for (lat, lon), name in REGIONS.items():
        kind = drylands.community(climate.at(lat, lon))
        assert (kind and kind.name) == name, (lat, lon, kind)
        if kind:
            assert all(m in props.MODELS for models, *_ in kind.big for m in models) and all(m in grass.SCRUB for m, _ in kind.small)
    assert drylands.community(climate.at(39.5, -117.07, 1500, "winter")) is None


def test_desert_lives_where_the_satellite_sees_it():
    found = {}
    for name, cover in (("scrub", 20), ("dunes", 60)):
        w = town(lat=32.29, lon=-111.03)
        w.canopy, w.landcover = None, raster.Picture(np.full((400, 400), cover, "u1"), lambda x: x + 200, lambda y: 200 - y)
        ground.build(w, pipeline.tiles_for(w))
        p = props.place(w, traffic.Graph(w))
        found[name] = sum("creosote" in i[0] or "cactus" in i[0] for i in p.items), sum(map(len, drylands.small(w, np.random.default_rng(1)).values()))
        for i in p.items:
            if "creosote" in i[0]:
                assert not w.layers["road"].contains(shapely.Point(i[1], i[2]))
    assert found["scrub"][0] > 150 and found["scrub"][1] > 500 and found["dunes"][0] < found["scrub"][0] / 15, found


def test_grid_squares():
    assert [satellite.square(*q) for q in ((32.29, -111.03), (31.08, -4.01), (-25.24, 130.98), (60.39, 5.32))] == [
        (12, "S", "VA"), (30, "R", "VV"), (52, "J", "FT"), (32, "V", "KN")]
    east, north = satellite.utm(48.8584, 2.2945, 31)
    assert abs(east - 448252) < 3 and abs(north - 5411955) < 3    # the Eiffel Tower


def test_wilderness_without_roads():
    w = town()
    w.roads, w.buildings, w.features = [], [], []
    with tempfile.TemporaryDirectory() as d:
        info = pipeline.generate(w, Path(d))
        assert info["roads"] == 0 and (Path(d) / "dlcpacks/rw2gta/dlc.rpf").stat().st_size > 1e5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
