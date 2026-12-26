"""Buildings on a small synthetic world, no network. usage: python tests/test_buildings.py"""
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from shapely import contains_xy, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.affinity import rotate, translate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fivefury import read_ydr, read_ytd  # noqa: E402

from rw2gta import aerial, buildings, facades, lidar, measured, openbuildings, panorama, pipeline, plans, roofs, rooms, rsc, streets, styles, yards  # noqa: E402
from rw2gta.export import Asset, export  # noqa: E402
from rw2gta.textures import to_gta  # noqa: E402
from rw2gta.world import DEFAULT_FLOORS, Area, Building, Road, World  # noqa: E402

KINDS = {"house": (10, 13, 6), "apartments": (18, 14, 14), "commercial": (16, 20, 8), "office": (30, 26, 70), "industrial": (30, 40, 8),
         "civic": (28, 18, 12), "religious": (12, 26, 11), "shed": (4, 6, 2.8)}
SHAPES = {
    "box": lambda a, b: box(-a / 2, -b / 2, a / 2, b / 2),
    "ell": lambda a, b: Polygon([(0, 0), (a, 0), (a, b * 0.5), (a * 0.5, b * 0.5), (a * 0.5, b), (0, b)]),
    "tee": lambda a, b: Polygon([(0, 0), (a, 0), (a, b * 0.4), (a * 0.7, b * 0.4), (a * 0.7, b), (a * 0.3, b), (a * 0.3, b * 0.4), (0, b * 0.4)]),
    "skew": lambda a, b: Polygon([(0, 0), (a, 1), (a * 0.9, b), (-1, b * 0.8)]),
    "odd": lambda a, b: Polygon([(0, 0), (a, 0), (a * 1.2, b * 0.6), (a * 0.5, b), (0, b * 0.7)]),
}
ROOF_SHAPES = ("", "gabled", "hipped", "half_hipped", "gambrel", "mansard", "skillion", "flat", "dome", "onion", "pyramidal")
PLACES = {"us": (46.2, -123.8), "us_sw": (34.0, -118.0), "uk": (52.5, -1.5), "europe": (49.9, 10.9), "france": (48.85, 2.35), "med": (41.9, 12.5), "nordic": (60.0, 15.0), "asia": (35.7, 139.7), "us_midwest": (42.0, -88.0),
          "us_mountain": (39.2, -106.8), "alps": (47.5, 13.6), "balkan": (50.0, 20.0), "desert": (24.7, 46.7), "tropic": (6.5, 3.4),
          "south_asia": (18.9, 72.8), "latin": (19.4, -99.1), "china": (30.6, 104.0), "russia": (55.7, 37.6), "lowlands": (52.4, 4.9), "oceania": (-33.9, 151.2), "cape": (-33.9, 18.4), "levant": (31.9, 35.9)}


def world(place="us", roof_shapes=("",), kinds=tuple(KINDS)) -> World:
    w = World.around(*PLACES[place], 700)
    x = np.arange(0, 720, 5.0)
    w.dem, w.dem_step = np.add.outer(x * 0.05, x * 0.02) + 5, 5.0        # a steady slope
    w.roads = [Road(f"r{i}", np.array([(-345.0, y), (345.0, y)]), "residential", 8.0, 2, False) for i, y in enumerate(range(-300, 340, 80))]
    i = 0
    for kind, (a, b, h) in ((k, KINDS[k]) for k in kinds):
        for shape in SHAPES.values():
            for rs in roof_shapes:
                p = shape(a, b)
                p = rotate(p, 90 * (i % 4) + 4 * (i % 3), origin="centroid")
                row, col = divmod(i, 14)
                p = translate(p, -310 + col * 47 - p.centroid.x, -300 + 42 + row * 80 - p.centroid.y)
                if abs(p.centroid.y) < 320:
                    w.buildings.append(Building(f"b{i}", p, float(h), max(DEFAULT_FLOORS[kind], round(h / 3.3)), kind, True, rs))
                i += 1
    return w


def signed_volume(mesh) -> float:
    return sum(float(np.einsum("ij,ij->i", pos[t[:, 0]], np.cross(pos[t[:, 1]], pos[t[:, 2]])).sum()) / 6
               for mat, _, pos, _, _, _, t in mesh.merged() if not mat.startswith("n_"))


def test_windows_are_lit_at_night():
    w = world("us", ("",))
    tiles = [b.poly.buffer(0.01) for b in w.buildings]
    near, far = buildings.build(w, tiles), buildings.build_lod(w, tiles)
    count = lambda meshes: sum(len(t) for m in meshes for mat, _, _, _, _, _, t in m.merged() if mat.startswith("n_win"))
    assert count(near) == count(far) > 20                    # the same windows from near and far


def check_meshes(place, shapes, kinds=tuple(KINDS)):
    w = world(place, shapes, kinds)
    tiles = [b.poly.buffer(0.01) for b in w.buildings]
    near, far = buildings.build(w, tiles), buildings.build_lod(w, tiles)
    plans = {p.b.id: p for p in w.building_plans[1]}
    for b, hd, lod in zip(w.buildings, near, far):
        what = f"{place} {b.kind} {b.id} {b.roof_shape}"
        assert hd.parts and lod.parts, what
        plan = plans[b.id]
        ground = w.height(*np.asarray(b.poly.exterior.coords).T)
        for mesh in (hd, lod):
            roof = []
            for mat, _, pos, uv, nrm, _, t in mesh.merged():
                assert np.isfinite(pos).all() and np.isfinite(uv).all() and np.isfinite(nrm).all(), what
                face = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
                size = np.linalg.norm(face, axis=1)
                assert (np.einsum("ij,ij->i", face, nrm[t[:, 0]])[size > 1e-6] > 0).all(), f"winding {what} {mat}"
                if mat.startswith("b_r_"):
                    assert (face[size > 1e-6][:, 2] > 0).all(), f"roof faces down: {what}"
                    roof += [Polygon(q) for q in pos[t][:, :, :2]]
            body = Polygon(plan.tiers[0].rings[0])
            skin = union_all([r.buffer(0.02) for r in roof]).buffer(0.35)
            assert body.difference(skin).area < 0.02 * body.area, f"roof has gaps: {what} {body.difference(skin).area:.1f} of {body.area:.1f}"
            low = min(pos[:, 2].min() for _, _, pos, *_ in mesh.merged())
            assert low < ground.min() + 0.01, f"floating: {what}"
        assert signed_volume(lod) > 0, f"inside out: {what}"
        solid = {c for m, c in lod.parts if not m.startswith("n_")}
        assert None not in solid and solid, what
        assert lod.triangle_count < 700 and hd.triangle_count < 16000, f"budget {what} {lod.triangle_count} {hd.triangle_count}"
    return sum(m.triangle_count for m in near), sum(m.triangle_count for m in far), {m for q in near + far for m, _ in q.parts}


def test_all_places():
    used = set()
    for place in PLACES:
        hd, lod, names = check_meshes(place, ("",))
        assert len(names) < 170, (place, len(names))
        used |= names
        print(f"  {place}: {hd} near, {lod} far, {len(names)} materials")
    for kinds in (("house", "shed"), ("apartments", "religious"), ("commercial", "industrial")):
        hd, lod, names = check_meshes("europe", ROOF_SHAPES, kinds)
        used |= names
        print(f"  every roof shape on {' and '.join(kinds)}: {hd} near, {lod} far")
    for n in used:
        img = pipeline.make_texture(n)
        assert img.dtype == np.uint8 and img.ndim == 3 and all(s & s - 1 == 0 for s in img.shape[:2]), n
        assert "." not in n, n


def test_styles_name_real_materials():
    for region, kinds in {**styles.REGIONS, **styles.US_PARTS}.items():
        for kind, table in kinds.items():
            for field, options in {**styles.GENERIC[kind], **table}.items():
                assert field in styles.Look.__dataclass_fields__, (region, kind, field)
                known = {"wall": facades.WALLS, "base": facades.WALLS, "gable": facades.WALLS, "foot": facades.WALLS, "skin": facades.ROOFS, "deck": facades.ROOFS, "trim": facades.TRIMS}
                for o in options.split() if field in known else ():
                    assert o == "same" or o in known[field], (region, kind, field, o)


def test_regions():
    for name, spot in PLACES.items():
        assert styles.region(*spot) in (name, "europe") if name == "alps" else styles.region(*spot) == name, (name, styles.region(*spot))
    named = " ".join(styles.COUNTRIES.values()).split()
    assert len(named) == len(set(named)) and set(styles.COUNTRIES) <= set(styles.REGIONS)


def test_small_homes():
    """Forty huts without a class are homes, four garden sheds beside houses are not."""
    w = world()
    w.buildings = [Building(f"h{i}", box(7 * (i % 8), 7 * (i // 8), 7 * (i % 8) + 5, 7 * (i // 8) + 5), 3.0, 1, "shed", False) for i in range(40)]
    w.buildings += [Building(f"s{i}", box(200 + 25 * i, 0, 204 + 25 * i, 4), 2.5, 1, "shed", False) for i in range(4)]
    w.buildings += [Building(f"m{i}", box(200 + 25 * i, 10, 210 + 25 * i, 22), 6.0, 2, "house", False) for i in range(4)]
    streets.settle(w)
    assert [b.kind for b in w.buildings] == ["house"] * 40 + ["shed"] * 4 + ["house"] * 4


def test_every_place_has_rules():
    for lat, lon in ((42.06, -87.98), (39.7, -105.5), (34.0, -118.2), (48.85, 2.35), (0.0, 0.0)):    # the middle of the USA once had none
        assert styles.rules_of(styles.region(lat, lon))["house"]["roof"]


def test_heights():
    """Fillers of an import give way to a measurement, real low houses do not, and the atlas is put right by mapped neighbours."""
    e, n = openbuildings.utm(-79.387139, 43.642567, 17, False)      # the CN Tower in Toronto
    assert abs(e - 630_084) < 3 and abs(n - 4_833_439) < 3
    paris = measured.corrected([12.0], [(19.8, 12.1)] * 200)[0]
    assert 13 < measured.corrected([12.0])[0] < 16 and 18 < paris < 21
    w = world()
    row = lambda name, i, y, height, known=True: Building(f"{name}{i}", box(14 * i, y, 14 * i + 10, y + 10), height, 1, "house", known, known=True)
    w.buildings = [row("filler", i, 0, 3.76) for i in range(24)] + [row("floors", i, 20, 3.3) for i in range(24)] + [row("none", i, 40, 6.6, False) for i in range(24)]
    old = openbuildings.load, measured.fetch
    try:
        openbuildings.load, measured.fetch = (lambda w, cache: lambda x, y: np.where(y < 60, 12.0, 0.0)), (lambda bbox, cache: np.zeros((0, 3)))
        measured.fill(w, None)
        assert {b.id.rstrip("0123456789"): round(b.height, 1) for b in w.buildings} == {"filler": 12.0, "floors": 3.3, "none": 12.0}
    finally:
        openbuildings.load, measured.fetch = old


def test_deterministic():
    a, b = (buildings.build(w := world(), [w.extent])[0] for _ in range(2))
    for x, y in zip(a.merged(), b.merged()):
        assert x[0] == y[0] and np.array_equal(x[2], y[2])


def test_laser_roofs():
    """The roof a laser would see is found again, also when the footprint lies a metre off."""
    rnd = np.random.default_rng(1)
    poly = rotate(box(0, 0, 14, 9), 20, origin=(0, 0))
    ring = np.asarray(poly.exterior.coords)[:-1]
    xy = rnd.uniform((-4, 0), (14, 14), (3000, 2))
    xy = xy[contains_xy(poly, *xy.T)]
    for shape in ("gable", "hip"):
        h = 3.0 + lidar._over(roofs.wings(ring, 0.5, shape, 99.0)[1], xy) + rnd.normal(0, 0.03, len(xy))
        got = lidar.fit(poly, xy + (0.9, 0.0), h)
        assert got.shape == shape and abs(got.eave - 3.0) < 0.4 and abs(got.pitch - 0.5) < 0.1, got
    flat = lidar.fit(poly, xy, 6 + rnd.normal(0, 0.03, len(xy)))
    assert flat.shape == "flat" and abs(flat.eave - 6) < 0.1, flat


def test_roof_colour_from_above():
    """Roofs get the colour of a photo taken from above, except below trees."""
    w = world()
    w.roads = [Road("r", np.array([(-345.0, 0.0), (345.0, 0.0)]), "residential", 12.0, 2, False)]
    spots = {"tile_red": (170, 112, 98), "tile_dark": (88, 86, 86), "": (60, 100, 50)}
    w.buildings = [Building(k, box(40 * i, 20, 40 * i + 12, 32), 7.0, 2, "house", True) for i, k in enumerate(spots)]
    img = np.full((1400, 1400, 3), (90, 120, 80), np.uint8)
    img[680:720] = 122
    for i, c in enumerate(spots.values()):
        img[700 - 64:700 - 40, 700 + 80 * i:700 + 80 * i + 24] = c
    real, aerial.picture = aerial.picture, lambda *a: img
    try:
        assert aerial.fill(w, None) == 2
    finally:
        aerial.picture = real
    for b in w.buildings:
        assert bool(b.roof_color) == bool(b.id) and (not b.id or aerial.nearest(styles.rgb(b.roof_color), "tile") == b.id), b


def test_wall_colour_from_street():
    """A brick wall north of a camera that looks east is found at the left, whatever the camera's tilt."""
    w = world()
    w.buildings = [Building("a", box(-8, 10, 8, 20), 9.0, 3, "house", True), Building("b", box(-8, 24, 8, 34), 9.0, 3, "house", True)]
    fronts = panorama._fronts(w)
    for pitch in (0.0, 0.15):
        photo = {"x": 0.0, "y": 0.0, "turn": np.pi / 2, "pitch": pitch, "roll": 0.0}
        chosen = panorama._choose(w, [photo], fronts)
        assert [fronts[k][0] for k in chosen[0]] == [0]                                  # the house behind is hidden
        img = np.full((512, 1024, 3), 122, np.uint8)
        row, col = panorama._pixels(photo, img.shape, np.array([(0.0, 10.0, 3.0)]))
        assert abs(col[0] - 256) < 12 and 150 < row[0] < 256
        img[100:250, 130:380] = (140, 72, 55)
        got = panorama.measure(w, photo, img, [fronts[k] for k in chosen[0]])
        assert styles.WALLS[panorama.nearest(got[0][0], ["brick_red", "stucco_cream"])][0] == "brick"
    assert panorama.nearest((120, 126, 134), ["stucco_white", "stucco_grey"]) == "stucco_grey"


def _hits(meshes, start, end) -> bool:
    """Does a straight line run into something solid?"""
    a, d = np.asarray(start, float), np.asarray(end, float) - start
    for mb in meshes:
        for _, collide, pos, _, _, _, tris in mb.merged():
            if collide:
                p, u, v = pos[tris[:, 0]], pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
                n = np.cross(u, v)
                det = -(n @ d)
                det = np.where(np.abs(det) < 1e-12, 1e-12, det)
                t, q = ((a - p) * n).sum(1) / det, np.cross(a - p, d)
                x, y = (v * q).sum(1) / det, -(u * q).sum(1) / det
                if ((t > 0) & (t < 1) & (x >= 0) & (y >= 0) & (x + y <= 1)).any():
                    return True
    return False


def test_rooms():
    """One can walk through the door of every kind of place, and nowhere else."""
    w = world()
    w.dem = np.full_like(w.dem, 5.0)
    w.places, w.buildings = [1], []
    for i, use in enumerate(rooms.KINDS):
        x, y = -330 + 28 * (i % 23), -292 + 80 * (i // 23)
        shell = Building(use, box(x, y, x + 14, y + 12), 8.0, 2, "civic" if i % 5 == 0 else "commercial", True)
        shell.use = use
        if i % 5:
            shell.shops = [(x + 7, y + 1, use)]
        w.buildings.append(shell)
    near, far = buildings.build(w, [w.extent]), buildings.build_lod(w, [w.extent])
    made = [(p, r) for p in w.building_plans[1] for r in p.rooms]
    assert len({r.use for _, r in made}) > 0.9 * len(rooms.KINDS), {r.use for _, r in made}
    for p, r in made:
        f = rooms.Frame(None, r.edge.a, r.edge.b, p.z + r.floor)
        mid = (r.door[0] + r.door[1]) / 2
        for z in (0.35, 1.0, 1.8):
            assert not _hits(near + far, f.at(mid, z, 1.0), f.at(mid, z, -1.6)), (r.use, "the door is blocked")
        assert _hits(near + far, f.at(mid, 1.0, -1.6), f.at(mid, -0.3, -1.6)), (r.use, "no floor")
        assert _hits(near + far, f.at(r.x0 + 0.1, 1.0, 1.0), f.at(r.x0 + 0.1, 1.0, -1.0)), (r.use, "no front wall")
        assert _hits(near + far, f.at(mid, 2.5, -1), f.at(r.x0 - 1, 2.5, -1)), (r.use, "no side wall")
    names = {m for mb in near for m, _ in mb.parts}
    assert {n for n in names if n.startswith("i_") and rooms.texture(n).ndim == 3} and rooms.SOLID in {m for mb in far for m, _ in mb.parts}
    w = world()
    w.options = pipeline.world.dataclasses.replace(w.options, rooms=0)
    near = buildings.build(w, [w.extent])
    assert not any(m.startswith("i_") for m, _ in near[0].parts)


def test_low_shops():
    """However low a shop is, one can walk through its door and under its awning."""
    seen = 0
    for high in (2.6, 3.4, 4.35, 5.0, 7.0):
        w = world()
        w.dem = np.full_like(w.dem, 5.0)
        w.places, w.buildings = [1], []
        for i in range(24):
            x, y = -330 + 28 * i, -292
            w.buildings.append(Building(f"{high} {i}", box(x, y, x + 14, y + 12), high, 1, "commercial", True, roof_shape="flat", shops=[(x + 7, y + 1, "ice")]))
        near = buildings.build(w, [w.extent])
        plans_ = w.building_plans[1]
        assert all(p.tiers[0].top >= 3.3 for p in plans_), high
        assert all(abs(p.tiers[-1].top + p.parapet - high) < 0.35 for p in plans_ if high > 4), high      # still as high as measured
        doors = [r.door[2] - r.floor for p in plans_ for r in p.rooms]
        assert doors and min(doors) >= 2.25, (high, doors)
        floor = min(p.z for p in plans_)
        for mb in near:
            for (mat, _), items in mb.parts.items():
                if mat.startswith("b_awn_"):
                    seen += 1
                    assert min(q[0][:, 2].min() for q in items) - floor > 2.05, high
    assert seen > 2


def _mall(**more):
    """A long flat building between a car park with aisles (south) and a yard for deliveries (north); the street is far away."""
    w = world()
    w.dem = np.full_like(w.dem, 5.0)
    w.places, w.areas = [1], []
    w.roads = [Road("s", np.array([(-300.0, -120.0), (300.0, -120.0)]), "tertiary", 9.0, 2, False)]
    w.roads += [Road(f"a{x}", np.array([(float(x), -80.0), (float(x), -12.0)]), "service", 6.0, 1, False, subclass="parking_aisle") for x in range(-70, 71, 18)]
    uses = ["hair", "cafe", "gym", "bar", "pizza", "books", "supermarket"]
    more = dict(dict(shops=[(-70 + 18 * i, 12, u) for i, u in enumerate(uses)], cls="retail", trade=True), **more)
    w.buildings = [Building("mall", box(-80, 0, 80, 30), 8.6, 3, "commercial", True, roof_shape="flat", **more)]
    return w


def test_shops_behind_a_car_park():
    """Shopping centres have one storey and their shops face the car park, not the yard behind."""
    w = _mall()
    near = buildings.build(w, [w.extent])
    plan = w.building_plans[1][0]
    assert plan.hall and len(plan.tiers[0].levels) == 2
    south, north = (next(e for e in plan.tiers[0].edges[0] if e.length > 100 and (e.b[0] > e.a[0]) == ahead) for ahead in (True, False))
    assert plan.shops(south) and not plan.shops(north) and len(south.shops) == 7
    units = plan.units(south)
    assert {u for _, _, u in units if u} == {"hair", "cafe", "gym", "bar", "pizza", "books", "supermarket"}
    assert units[0][0] == 0 and abs(units[-1][1] - south.length) < 1e-6 and all(abs(p[1] - q[0]) < 1e-6 for p, q in zip(units[:-1], units[1:]))
    assert max(b - a for a, b, _ in units) == next(b - a for a, b, u in units if u == "supermarket") > 12      # wider than the others
    drawn = {mat for mb in near for mat, _ in mb.parts}
    assert "b_shop" in drawn and not any(m.startswith("b_win_") for m in drawn)
    for more in (dict(counted=True), dict(shops=[], trade=False), dict(shops=[], trade=False, use="garage")):     # storeys somebody counted, offices, workshops
        w = _mall(**more)
        plan = plans.all_plans(w)[1][0]
        assert not plan.hall and len(plan.tiers[0].levels) > 2


def test_shop_paths():
    """A shop away from the street gets paving in front of its windows and a walk to the street."""
    w = world()
    w.dem = np.full_like(w.dem, 5.0)
    w.places, w.areas = [1], []
    w.roads = [Road("s", np.array([(-300.0, 0.0), (300.0, 0.0)]), "residential", 8.0, 2, False)]
    w.buildings = [Building("shop", box(0, 20, 12, 34), 4.0, 1, "commercial", True, roof_shape="flat", shops=[(6, 21, "ice")])]
    paths = yards.pave(w)[1]
    assert paths.contains(Point(6, 19)) and paths.contains(Point(6, 10)) and paths.distance(LineString(w.roads[0].line)) < 4.0
    w.buildings.append(Building("kiosk", box(3, 8, 9, 12), 3.0, 1, "commercial", True))
    for name in ("building_plans",):
        if hasattr(w, name):
            delattr(w, name)
    paths = yards.pave(w)[1]
    assert paths.contains(Point(6, 19)) and not paths.contains(Point(6, 14))


def test_raised_and_special():
    """Buildings above the ground stand on something, and everything that is no house is drawn in both versions."""
    w = world()
    w.buildings = [Building("up", box(-20, -14, 20, 0), 20.0, 4, "civic", True, min_height=6.0)]
    for i, kind in enumerate(("canopy", "tank", "greenhouse", "carpark", "stadium", "stand")):
        w.buildings.append(Building(kind, box(-330 + 110 * i, 100, -240 + 110 * i, 170), 9.0, 2, "industrial", True, special=kind))
    w.areas = [Area(box(125, 114, 185, 156), "pitch")]
    tiles = [b.poly.buffer(0.01) for b in w.buildings]
    near, far = buildings.build(w, tiles), buildings.build_lod(w, tiles)
    assert w.building_plans[1][0].posts, "nothing holds the building up"
    for b, n, f in zip(w.buildings, near, far):
        assert n.parts and f.parts and all(c for m, c in f.parts if not m.startswith("n_")), b.id


def test_files():
    w = world()
    tiles = pipeline.split(w.extent, 4)
    near, far = buildings.build(w, tiles), buildings.build_lod(w, tiles)
    assets = [Asset(f"t{i}", n, (t.centroid.x, t.centroid.y), 1200.0, f) for i, (t, n, f) in enumerate(zip(tiles, near, far)) if n.parts]
    names = sorted({m for a in assets for q in (a.mesh, a.far) for m, _ in q.parts})
    encoded = {n: to_gta(pipeline.make_texture(n)) for n in names}
    raw = rsc.ytd(encoded)
    assert {t.name for t in read_ytd(raw).textures} == set(names)
    assert len(raw) < 24e6 and sum(len(m) for v in encoded.values() for m in v[3]) < 24e6
    check_pages(raw, encoded)
    with tempfile.TemporaryDirectory() as d:
        export("test", assets, {"test_c": near + far}, {n: pipeline.make_texture(n) for n in names}, Path(d))
        for a in assets:
            ydr = read_ydr((Path(d) / "stream" / f"{a.name}.ydr").read_bytes())
            for level, mesh in (("high", a.mesh), ("medium", a.far)):
                got = list(ydr.iter_meshes(lod=level))
                assert sum(len(m.indices) // 3 for m in got) == mesh.triangle_count, (a.name, level)
                assert all(len(m.positions) <= 65535 for m in got)
                assert {m.texture_names[0] for m in got} <= set(names), "a model names a texture that is not in the dictionary"


def check_pages(raw: bytes, encoded):
    """No texture may cross a memory page: the game loads every page on its own."""
    sys_flags, gfx_flags = struct.unpack_from("<II", raw, 8)
    page = rsc.PAGE << (gfx_flags & 15)
    body = zlib.decompress(raw[16:], -15)
    count = struct.unpack_from("<H", body, 0x28)[0]
    pointers = struct.unpack_from("<Q", body, 0x30)[0] & 0x0FFFFFFF
    sizes = {k: sum(map(len, v[3])) for k, v in encoded.items()}
    for i in range(count):
        t = struct.unpack_from("<Q", body, pointers + 8 * i)[0] & 0x0FFFFFFF
        name_at = struct.unpack_from("<Q", body, t + 0x28)[0] & 0x0FFFFFFF
        name = body[name_at:body.index(b"\0", name_at)].decode()
        at = struct.unpack_from("<Q", body, t + 0x70)[0] - 0x60000000
        assert at // page == (at + sizes[name] - 1) // page, f"{name} straddles a page"


def test_photo_from_a_busy_service():
    """Pieces that a service will not draw at once come in quarters, and a missing one does not lose the photo."""
    import io
    from PIL import Image
    ask = lambda url, layer, box, wide, high: (box, wide, high)

    def get(q, **_):
        (x0, y0, x1, y1), wide, high = q
        if max(wide, high) > 500 or (x0 < 0.0001 and y1 > 0.0119):       # the corner in the north-west never comes
            raise OSError("504")
        raw = io.BytesIO()
        Image.new("RGB", (wide, high), (10 + round(x0 * 1e4), 200, 10 + round(y0 * 1e4))).save(raw, "PNG")
        return raw.getvalue()
    real, aerial.overture._get = aerial.overture._get, get
    try:
        img, share = aerial._drawn(ask, "", "", (0.0, 0.0, 0.012, 0.012))
    finally:
        aerial.overture._get = real
    px = np.asarray(img)
    assert 0.95 < share < 0.999 and not px[:300, :300].any() and px[500:, 500:].all()
    assert px[-1, -1, 0] > px[-1, 0, 0] and px[0, -1, 2] > px[-1, -1, 2]      # east is right, north is up


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name, flush=True)
            fn()
    print("ok")
