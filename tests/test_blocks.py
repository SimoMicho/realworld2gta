"""Large maps are built in blocks that have to fit together. No network: python tests/test_blocks.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fivefury import RpfArchive  # noqa: E402
from rw2gta import blocks, climate, ground, life, navmesh, pipeline, terrain  # noqa: E402
from rw2gta.export import ORIGIN  # noqa: E402
from rw2gta.world import Area, Building, Road, World  # noqa: E402


def town(size=1800.0) -> World:
    """A slope with streets every 130 m, houses, a park and a lake across the borders of the blocks."""
    half = size / 2
    w = World.around(46.19, -123.83, size)
    w.dem_step = 5.0
    y, x = np.mgrid[-half:half + 1:5.0, -half:half + 1:5.0]
    w.dem = 14 + 0.01 * x + 3 * np.sin(y / 90)
    lake = shapely.Point(-half + blocks.SIDE, 60).buffer(45)
    w.water, w.lakes = lake, [(lake, 14.0)]
    lines = np.arange(-half + 70, half, 130.0)
    for i, at in enumerate(lines):
        for k in (0, 1):
            pts = np.array([(at, c)[::1 if k == 0 else -1] for c in (-half, *lines, half)], float)
            ends = [(f"{i}/{j}" if k == 0 else f"{j}/{i}", (c + half) / size) for j, c in enumerate(lines)]
            w.roads.append(Road(f"r{k}{i}", pts, "secondary" if i == 4 else "residential", 11.0 if i == 4 else 8.0, 2, False, connectors=ends))
    streets = shapely.union_all([shapely.LineString(r.line).buffer(r.width / 2 + 4) for r in w.roads])
    w.areas = [Area(shapely.box(100, 100, 340, 330), "park"), Area(w.extent, "residential")]
    for a in np.arange(-half + 20, half - 20, 26.0):
        for b in np.arange(-half + 20, half - 20, 31.0):
            lot = shapely.box(a, b, a + 12, b + 10)
            if not lot.intersects(streets) and not lot.intersects(lake.buffer(6)) and not lot.intersects(w.areas[0].poly) and (int(a) * 7 + int(b)) % 3 == 0:
                w.buildings.append(Building(f"b{a}{b}", lot, 6.0, 2, "house", True))
    terrain.grade(w)
    climate.of(w)
    return w


def test_cores():
    assert blocks.tidy(8400) == blocks.LARGEST
    for size in (400, 800, 900, 1200, 1500, 1800, 2100, 3600):
        w = World.around(10, 10, blocks.tidy(size))
        made = blocks.cores(w)
        assert abs(sum(c.area for c in made) - w.extent.area) < 1 and shapely.union_all(made).equals(w.extent), size
        assert (len(made) == 1) == (size <= blocks.WHOLE)
        for c in made if len(made) > 1 else ():
            assert all(abs(v / 150 - round(v / 150)) < 1e-9 for v in c.bounds), "borders lie on the grid of the navigation mesh"
            view = w.view(c, blocks.MARGIN)
            assert abs(c.area + sum(r.area for r in blocks._rim(view)) - view.extent.area) < 1
        p = np.random.default_rng(1).uniform(w.x0, w.x1, (500, 2))
        p = np.vstack((p, [(w.x1, w.y1), (0, 0), (300, 300), (w.x0, 0)]))
        assert (sum(w.view(c, blocks.MARGIN).mine(*p.T).astype(int) for c in made) == 1).all(), "every point has one owner"


def test_seams():
    w = town()
    a, b = blocks.cores(w)[3:5]                              # neighbours with the lake and streets between them
    edges, rims = [], []
    for c, side in ((a, 2), (b, 0)):
        v = w.view(c, blocks.MARGIN)
        g = ground.build(v, blocks.tiles_for(c), rim=blocks._rim(v))
        pos = np.concatenate([i[0] for mb in g for (m, _), its in mb.parts.items() if m not in ("water", "curb", "wall") and not m.startswith(("y_", "b_")) for i in its])
        edges.append(np.unique(np.round(pos[np.abs(pos[:, 0] - c.bounds[side]) < 0.004][:, 1:], 2), axis=0))
        rims.append(navmesh.part(v, life.surface_of(v), ORIGIN))
    for p, q in (edges, edges[::-1]):
        assert len(p) > 40
        for y, z in p:
            assert np.min(np.where(np.abs(q[:, 0] - y) < 0.06, np.abs(q[:, 1] - z), 9)) < 0.05, "a crack between two blocks"
    seam = round((a.bounds[2] + ORIGIN[0] - navmesh.GRID_MIN) / navmesh.SNAP)
    left, right = ({k for k in r.rim if k[0] == k[2] == seam} for r in rims)
    answered = left & {(k[2], k[3], k[0], k[1]) for k in right}
    assert len(answered) > 0.9 * len(left) > 20, "people have to find across"


def test_outlines_that_cannot_be_snapped():
    """What GEOS refuses is repaired, or the block starts again; the map is not lost."""
    good = shapely.set_precision
    odd = [shapely.Polygon([(0, 0), (4, 4), (4, 0), (0, 4)]), shapely.Point(9, 9).buffer(3), None, shapely.Polygon()]
    out = good(np.array(odd, object), 0.02)
    assert out[2] is None and out[3].is_empty and abs(out[1].area - odd[1].area) < 0.1

    real = shapely.Polygon([(-1509.3946040499372, 908.4698486888384), (-1506.3914814332443, 908.4403063672886), (-1506.080589421595, 900.0), (-1509.0826238702316, 900.0), (-1509.442508196783, 909.7703828308931), (-1509.3946040499372, 908.4698486888384)])      # a yard that ended the first 6 km map on a PC
    snapped = good(real, 0.02)
    assert snapped.is_valid and abs(snapped.area - real.area) < 0.2

    w, calls = town(900.0), []
    view = w.view(blocks.cores(w)[0], blocks.MARGIN)
    plain, failing = blocks._build, [2]

    def moody(job, progress):
        calls.append((ground.SHIFT, "spoiled" in vars(job.view)))
        job.view.spoiled = True
        if failing[0]:
            failing[0] -= 1
            raise shapely.errors.GEOSException("TopologyException: unable to assign free hole to a shell")
        return "made"
    blocks._build = moody
    try:
        assert blocks.build(blocks.Job(view, "t", "t000", Path("."), 0, False)) == "made"
    finally:
        blocks._build = plain
    assert calls == [(s, False) for s in blocks.SHIFTS] and ground.SHIFT == (0.0, 0.0)


def test_whole_map():
    w = town()
    steps = []
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        info = pipeline.generate(w, out, progress=lambda m, f=0.0: steps.append((m, f)))
        assert info["blocks"] == 9 and info["size_m"] == [1800, 1800] and max(f for m, f in steps if "blocks" in m) == 1
        assert json.loads((out / "map.json").read_text())["buildings"] == len(w.buildings) and not (out / "work").exists()
        scene = json.loads((out / "preview/scene.json").read_text())
        assert (out / "preview/scene.bin").stat().st_size == 24 * scene["vertices"] + 4 * scene["indices"]
        assert all((out / f"preview/{q['texture']}.png").exists() for q in scene["draws"])
        names = {f.name for f in (out / "stream").iterdir()}
        assert sum(n.startswith("navmesh") for n in names) == 144 and sum("_x" in n for n in names) == 36
        with RpfArchive.from_path(out / info["pack"], load_nested=True) as pack:
            packed = {e.name for child in pack.children for e in child._collect_entries() if "." in e.name}
        assert names <= packed, sorted(names - packed)[:5]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
