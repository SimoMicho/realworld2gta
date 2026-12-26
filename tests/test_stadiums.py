"""Tracks, sports fields and stands. No network: python tests/test_stadiums.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import buildings, ground, nature, pipeline, special, sports, stadiums, world  # noqa: E402
from rw2gta.world import Area, Building, Road, World  # noqa: E402

HALF = 200.0
SCAN = stadiums.scan
OVAL = LineString(((0, -42), (0, 42))).buffer(41, quad_segs=16)
LAP = OVAL.difference(OVAL.buffer(-9.8))


def town(lat=42.0, lon=-88.0, school=True, sport="soccer", surface="", solid=False) -> World:
    """A track with a field between a school in the east and a street in the west."""
    w = World.around(lat, lon, 2 * HALF)
    w.dem_step, w.country = 5.0, "US" if lon < 0 else "DE"
    w.dem = np.full((81, 81), 10.0)
    w.water = shapely.Polygon()
    w.lakes, w.places = [], []
    w.roads = [Road("street", np.array(((-80.0, -200), (-80, 200))), "residential", 8.0, 2, False, connectors=[("a", 0.0), ("b", 1.0)])]
    w.buildings = [Building("s", box(110, -60, 180, 60), 9.0, 2, "civic", True, cls="school")]
    w.areas = [Area(OVAL if solid else LAP, "track", "athletics"), Area(box(-26, -50, 26, 50), "pitch", sport, surface)]
    if school:
        w.areas.append(Area(box(-75, -190, 190, 190), "school"))
    return w


def fill(w, points=None, photo=None):
    stadiums.scan = lambda *_: points
    stadiums.find(w, None, photo)
    special.find(w)
    return w


def cloud(rows, hill=0.0):
    """Laser points of flat ground with raked strips: (x0, y0, x1, y1, low, high, whether x1 is the high end)."""
    r = np.random.default_rng(1)
    q = r.uniform((-90, -110), (90, 110), (90_000, 2))
    z, kind = 200 + hill * q[:, 0] + r.normal(0, 0.03, len(q)), np.full(len(q), 2.0)
    for x0, y0, x1, y1, low, high, cls in rows:
        k = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1)
        t = (q[k, 0] - x0) / (x1 - x0)
        z[k], kind[k] = 200 + low + (high - low) * t, cls
    return np.column_stack((q, z, kind, np.ones(len(q))))


def test_stands_in_a_laser_scan():
    f = stadiums.Field(OVAL)
    seen = cloud([(46, -30, 59, 30, 1.6, 6.8, 6), (-54, -22, -48, 24, 3.0, 1.5, 1),
                  (62, -80, 80, -60, 5.0, 5.0, 6), (-75, 40, -60, 60, 4.0, 9.0, 5)])                   # a flat roof and trees are none
    got = stadiums.find_stands(seen, f)
    assert len(got) == 2, got
    big, small = sorted(got, key=lambda g: -g[0].area)
    assert big[0].symmetric_difference(box(46, -30, 59, 30)).area < 0.25 * big[0].area and small[0].intersection(box(-54, -22, -48, 24)).area > 0.8 * 276
    assert 6.2 < big[1].back < 7.2 and big[1].way[0] < -0.99 and small[1].way[0] > 0.99
    assert not stadiums.find_stands(seen, f, box(40, -40, 70, 40).union(box(-60, -30, -44, 30)))      # already in the building data
    assert not stadiums.find_stands(cloud([]), f)


def test_a_scan_fits_every_map_of_the_place():
    keep = stadiums.lidar.scans, stadiums.lidar.fetch
    w, other = town(), town(42.001, -88.002)
    east, north = (w.lon0 - other.lon0) * other.kx, (w.lat0 - other.lat0) * world.M_LAT
    r = np.random.default_rng(2)
    stadiums.lidar.scans = lambda _: ["x"]
    stadiums.lidar.fetch = lambda _, lo, hi, scale: np.column_stack((r.uniform(lo, hi, (90_000, 2)), np.zeros(90_000), np.full(90_000, 2.0), np.ones(90_000)))
    world._tile, tile = lambda *_: np.zeros((256, 256)), world._tile
    try:
        with tempfile.TemporaryDirectory() as d:
            a = SCAN(w, box(-60, -90, 60, 90), Path(d))
            b = SCAN(other, box(-60 + east, -90 + north, 60 + east, 90 + north), Path(d))
            assert len(list(Path(d).iterdir())) == 1
    finally:
        world._tile = tile
        stadiums.lidar.scans, stadiums.lidar.fetch = keep
    assert abs(a[:, :2]).max() < 91 and np.abs(b[:, :2] - a[:, :2] - (east, north)).max() < 0.05


def test_american_school():
    w = fill(town())
    v, stands = w.venues[0], [b for b in w.buildings if b.stand]
    assert len(stands) == 2 and all(b.special == "stand" for b in stands)
    big = max(stands, key=lambda b: b.poly.area)
    assert big.poly.centroid.x > 0 and big.stand.box and not any(b.poly.intersects(OVAL) for b in stands)            # on the side of the school
    street = LineString(w.roads[0].line).buffer(4)
    assert not any(b.poly.intersects(street) for b in stands)
    kinds = [g[0] for g in v.gear]
    assert kinds.count("posts") == 2 and kinds.count("goal") == 2, kinds
    assert kinds.count("gate") == 1 and kinds.count("mast") >= 2, kinds
    assert {"chalk", "chalk_yellow", "turf", "turf_dark", "track_red"} <= set(v.paint) and v.lined
    assert v.paint["chalk"].intersection(v.paint["chalk_yellow"]).area < 0.01
    x0, y0, x1, y1 = v.paint["turf_dark"].bounds
    assert abs(y1 - y0 - 109.7) < 1 and abs(x1 - x0 - 48.8) < 0.5
    fence = shapely.union_all([f[0] for f in v.fences])
    assert fence.length > 300 and not fence.intersects(OVAL) and not any(fence.intersects(b.poly) for b in stands)
    gate = next(g for g in v.gear if g[0] == "gate")
    assert 1.5 < fence.distance(Point(gate[1])) < 4 and gate[2][0] * (145 - gate[1][0]) > 0 or gate[1][1] ** 2 > 50 ** 2


def test_elsewhere_nothing_is_invented():
    w = fill(town(48.0, 7.8, sport="soccer", surface="artificial_turf"))
    assert not [b for b in w.buildings if b.stand] and not w.venues[0].fences and not w.venues[0].gear
    fields = sports.plan(w)
    assert "chalk_yellow" not in fields and "turf_dark" not in fields and fields["turf"].area > 5000
    assert [g[0] for g in w.gear].count("goal") == 2
    lanes = w.venues[0].paint["chalk"]
    assert LineString(((-60, 0), (0, 0))).intersection(lanes).geom_type == "MultiLineString"
    assert len(shapely.get_parts(LineString(((-60, 0.5), (0, 0.5))).intersection(lanes))) == 8
    again = fill(town(48.0, 7.8, solid=True)).venues[0]
    assert again.inner.symmetric_difference(w.venues[0].inner).area < 60


def test_what_the_photo_says():
    w = town()
    img = np.zeros((800, 800, 3), np.uint8)
    y, x = np.mgrid[199.75:-200:-0.5, -199.75:200:0.5]
    img[:] = (144, 154, 116)
    img[shapely.contains_xy(LAP, x, y)] = (110, 130, 175)
    on = town()
    fill(on, photo=img)
    assert "track_blue" in on.venues[0].paint and "turf" not in on.venues[0].paint                    # the same green as the lawn
    img[shapely.contains_xy(OVAL.buffer(-9.8), x, y)] = (138, 164, 137)
    fill(w, photo=img)
    assert "turf" in w.venues[0].paint
    black = fill(town(), photo=np.zeros_like(img)).venues[0].paint
    assert "track_red" in black and "turf" in black                                                    # no picture came: as usual


def test_both_sports_on_a_plain_field():
    w = town(48.0, 7.8)
    w.areas = [Area(box(-27, -58, 27, 58), "pitch", "american_football;soccer"), Area(box(60, 0, 71, 24), "pitch", "tennis"), Area(box(75, 0, 86, 24), "pitch", "tennis")]
    fill(w)
    got = sports.plan(w)
    assert got["chalk_yellow"].area > 20 and got["chalk"].area > 150 and got["court_blue"].within(got["court_green"].buffer(0.1))
    assert [g[0] for g in w.gear].count("fence") == 1 and [g[0] for g in w.gear].count("posts") == 2


def test_meshes():
    w = fill(town())
    tiles = pipeline.tiles_for(w)
    made = ground.build(w, tiles) + buildings.build(w, tiles) + buildings.build_lod(w, tiles)
    seen = set()
    for mb in made:
        for mat, _, pos, uv, nrm, _, tris in mb.merged():
            assert np.isfinite(pos).all() and np.isfinite(uv).all() and np.isfinite(nrm).all(), mat
            seen.add(mat)
    assert {"turf", "turf_dark", "chalk_yellow", "track_red", "b_t_steel", "b_t_yellow", "b_t_navy"} <= seen, seen


def test_no_yard_on_the_track():
    w = town()
    w.buildings.append(Building("shed", box(60, 60, 68, 72), 4.0, 1, "house", True))
    assert fill(w).buildings[1].kind == "civic"
    w = town()
    w.areas.pop()
    w.buildings += [Building("kiosk", box(50, 50, 58, 62), 4.0, 1, "house", True), Building("home", box(75, 0, 87, 10), 6.0, 2, "house", True, known=True)]
    fill(w)
    assert [b.kind for b in w.buildings if b.id in ("kiosk", "home")] == ["civic", "house"]
    w.strata = ground.plan(w, pipeline.tiles_for(w))
    assert not any(f[0].intersects(OVAL) for f in w.fences)


def test_blocks_see_the_same():
    w = fill(town())
    v = w.view(box(-HALF, -HALF, 0, HALF), 75.0)
    assert v.venues[0].paint["chalk"].equals(w.venues[0].paint["chalk"]) and w.view(box(150, 150, 200, 200), 10.0).venues == []


def test_school_lawn_is_mown():
    w = fill(town())
    keep, nature.wild = nature.wild, lambda _: {"meadow": box(-HALF, -HALF, HALF, HALF)}
    try:
        w.strata = ground.plan(w, pipeline.tiles_for(w))
    finally:
        nature.wild = keep
    wild = w.ground["meadow"]
    assert wild.intersection(box(-75, -190, 190, 190)).area < 5 and wild.area > 5000


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("ok")
