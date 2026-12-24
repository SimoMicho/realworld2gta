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
from rw2gta import climate, gardens, ground, nature, pipeline, props, raster, traffic, world  # noqa: E402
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
    plans = [p for p in w.building_plans[1] if p.kind == "house"]
    land = gardens._parcels(plans, w.extent.difference(solid), w.extent)
    assert sum(a.intersection(b).area for i, a in enumerate(land) for b in land[:i]) < 5     # nobody shares a yard
    for p, q in zip(plans, land):
        assert q.distance(p.b.poly) < 0.1 and q.area > 100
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


def test_far_trees_are_ragged():
    for make in (nature._fir, nature._crown):
        v, t, n = make(np.random.default_rng(1))
        assert len(t) <= 48 and 0.85 < v[:, 2].max() <= 1.1 and t.max() < len(v) == len(n)
        a, b, c = v[t].transpose(1, 0, 2)
        side = np.cross(b - a, c - a)
        assert (np.einsum("ij,ij->i", side, n[t].mean(1)) > 0).mean() > 0.95      # faces look outwards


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
