"""Maps in the place of Los Santos: what the pack hides, the sea, and that removing it leaves nothing behind. python tests/test_santos.py"""
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fivefury import RpfArchive, Ymap, read_ybn, read_ynd, read_ynv  # noqa: E402
from fivefury.heightmap import build_heightmap_bytes, create_heightmap, read_heightmap  # noqa: E402
from test_app import XML, archive  # noqa: E402
from rw2gta import blocks, game, navmesh, santos, world  # noqa: E402
from rw2gta.export import write_pack  # noqa: E402
from rw2gta.rpfedit import Rpf  # noqa: E402


def quad(x0, x1, y0, y1, z, kind=0):
    return (f'<Item>\r\n   <minX value="{x0}" />\r\n   <maxX value="{x1}" />\r\n   <minY value="{y0}" />\r\n   <maxY value="{y1}" />\r\n'
            f'   <Type value="{kind}" />\r\n   <IsInvisible value="false" />\r\n   <z value="{z:.6f}" />\r\n  </Item>\r\n')


WATER = ('<?xml version="1.0" encoding="UTF-8"?>\r\n<WaterData>\r\n <WaterQuads>\r\n' + quad(-4000, -3000, -4000, 8000, 30) + quad(-3000, 4500, -4000, -2000, 0)
         + ' </WaterQuads>\r\n <CalmingQuads>\r\n <Item><minX value="1" /></Item>\r\n </CalmingQuads>\r\n <WaveQuads>\r\n <Item><minX value="2" /></Item>\r\n </WaveQuads>\r\n'
         '</WaterData>\r\n')


def test_where_maps_lie(_):
    for size, alone in ((900, False), (3600, False), (3900, True), (8400, True)):
        w = world.World.around(42.0, -88.0, size)
        assert w.alone == alone and w.origin == (santos.MIDDLE if alone else santos.SEA)
        for axis in (0, 1):
            lo, hi = w.origin[axis] - size / 2, w.origin[axis] + size / 2
            assert max(navmesh.GRID_MIN, -8192) <= lo and hi <= 8192
            assert w.origin[axis] % navmesh.CELL == 0
    assert w.view(w.extent.buffer(-600, join_style="mitre"), 75).origin == santos.MIDDLE     # a block lies where its map does


def test_hide(root):
    tmp, hidden = root / "stream", root / "hidden"
    tmp.mkdir(), hidden.mkdir()
    own = {"rw2gta_map.ymap": b"a", "navmesh[111][111].ynv": b"b", "nodes400.ynd": b"c"}
    assert set(own) - {"rw2gta_map.ymap"} <= set(santos.names())
    for n, data in own.items():
        (tmp / n).write_bytes(data)
    count = santos.hide(tmp, hidden)
    files = {f.name: f for d in (tmp, hidden) for f in d.iterdir()}
    assert len(files) == count + len(own) and all(files[n].read_bytes() == d for n, d in own.items())      # the map keeps its own
    assert {n for n in santos.names() if n.endswith((".ymap", ".ybn", ".ynd"))} <= set(files)
    assert not any(k in n for n in files for k in ("prologue", "h4_"))
    assert all(f.read_bytes()[:4] == b"RSC7" for n, f in files.items() if n not in own)
    ymap = Ymap.from_bytes(next(f for n, f in files.items() if n.endswith(".ymap") and n not in own).read_bytes())
    assert not ymap.entities and not ymap.parent
    assert read_ybn(next(f for n, f in files.items() if n.endswith(".ybn")).read_bytes()).bound is not None
    nodes = read_ynd(files["nodes335.ynd"].read_bytes()).nodes
    assert len(nodes) == 2 and all(n.position.z == santos.DEEP and n.state_flags and len(n.links) == 1 for n in nodes)
    assert len(read_ynv(files["navmesh[102][102].ynv"].read_bytes()).polys) == 1
    for n in own:                                            # an odd content would not be packed
        (tmp / n).unlink()
    (tmp / "a.ytd").write_bytes(b"a")
    (tmp / "rw2gta_types.ityp").write_bytes(b"b")
    write_pack("rw2gta", tmp, root, hidden)
    xml = (root / "content.xml").read_text()
    enabled = set(re.findall(r"<Item>(dlc_rw2gta:[^<]*)</Item>", xml))
    assert len(enabled) == xml.count("<fileType>") and xml.count('<overlay value="true"') == xml.count("RPF_FILE")
    assert '<order value="0"' in (root / "setup2.xml").read_text()


def test_water(_):
    xml = santos.water(WATER)
    part = re.search("<WaterQuads>(.*)</WaterQuads>", xml, re.S)[1]
    q = [tuple(float(re.search(f'<{k} value="([^"]*)"', i)[1]) for k in ("minX", "maxX", "minY", "maxY", "z")) for i in re.findall("<Item>.*?</Item>", part, re.S)]
    assert {i[4] for i in q} == {0} and sum((b - a) * (d - c) for a, b, c, d, _ in q) == 8500 * 12000            # sea everywhere, once
    assert (min(i[0] for i in q), max(i[1] for i in q), min(i[2] for i in q), max(i[3] for i in q)) == (-4000, 4500, -4000, 8000)
    assert xml.count("<Item>") == len(q) and xml.count("WaveQuads") == 2
    try:
        santos.water("<WaterData/>")
        raise AssertionError
    except ValueError:
        pass


HILLS = build_heightmap_bytes(create_heightmap([[150.0] * 41] * 61, [[700.0] * 41] * 61, bounds=(-4000, -4000, -200, 4200, 8200, 830)))


def test_heights(_):
    info = {"chart": [-1500.0, 4500.0, 6000.0], "spawn": (1500, 1500, 20.0)}
    for more, top in (({}, 140), ({"heights": [-4.0, 61.0]}, 61)):
        old, new = read_heightmap(HILLS), read_heightmap(santos.heights(HILLS, info | more))
        assert (new.columns, new.rows, new.bounds) == (old.columns, old.rows, old.bounds)
        z = lambda v: old.bounds.min_z + v / 255 * (old.bounds.max_z - old.bounds.min_z)
        at = lambda x, y: int((y + 4000) // 200) * 41 + int((x + 4000) // 200)
        for x, y in ((-1450, -1450), (1500, 1500), (4100, 4450)):                 # below the lowest ground, just above the highest roof
            assert z(new.minimum_cells[at(x, y)]) < 0 and top <= z(new.maximum_cells[at(x, y)]) < top + 15
        for x, y in ((-2100, 0), (0, 4900), (0, -3900)):
            assert new.minimum_cells[at(x, y)] == new.maximum_cells[at(x, y)] == 0


def test_heights_in_the_game(tmp):
    root, pack, path = tmp / "gta", tmp / "dlc.rpf", "common/" + game.HEIGHTS
    for file, inside in (("update/update.rpf", {game.DLCLIST: XML, path: HILLS}), ("common.rpf", {game.WATER: WATER.encode(), game.HEIGHTS: HILLS})):
        a = RpfArchive.empty(Path(file).name)
        for name, data in inside.items():
            a.file(name, data)
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        a.save(root / file)
    (root / "GTA5.exe").write_bytes(b"")
    pack.write_bytes(b"map")
    game.running = lambda: False
    big = {"spawn": (1, 2, 3), "alone": True, "chart": [-1500.0, 4500.0, 6000.0]}
    now = lambda: Rpf(root / "mods/update/update.rpf").read(path)
    for _ in range(2):
        game.install(root, pack, big)
        assert now() == Rpf(root / "mods/common.rpf").read(game.HEIGHTS) == santos.heights(HILLS, big)
    game.install(root, pack, {"spawn": (1, 2, 3)})
    assert now() == HILLS and not (root / "mods/common.rpf").exists()
    game.install(root, pack, big)
    game.uninstall(root)
    assert now() == HILLS and not list((root / "mods").glob("*RealWorld2GTA*"))


def test_install_and_remove(tmp):
    root, pack = tmp / "gta", tmp / "dlc.rpf"
    archive(root / "update/update.rpf")
    common = RpfArchive.empty("common.rpf")
    common.file(game.WATER, WATER.encode())
    common.file("data/other.txt", b"hello")
    common.save(root / "common.rpf")
    (root / "GTA5.exe").write_bytes(b"")
    pack.write_bytes(b"map")
    game.running = lambda: False
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    big, small = {"spawn": (1, 2, 3), "alone": True}, {"spawn": (1, 2, 3)}
    copy = root / "mods/common.rpf"
    sea = lambda: Rpf(copy).read(game.WATER).decode()

    game.install(root, pack, big)
    assert sea() == santos.water(WATER) and Rpf(copy).read("data/other.txt") == b"hello"
    game.install(root, pack, big)                            # again: still made from the game's own list
    assert sea() == santos.water(WATER)
    game.install(root, pack, small)                          # a small map lies beside Los Santos, so the lakes are back
    assert not copy.exists()
    game.install(root, pack, big)
    game.uninstall(root)
    left = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert left == {p.as_posix() for p in before} | {"mods/update/update.rpf"}

    copy.write_bytes((root / "common.rpf").read_bytes())     # another mod has its own common.rpf, with its own water
    Rpf(copy).replace(game.WATER, b"<WaterData>" + WATER.encode())
    game.install(root, pack, big)
    game.install(root, pack, big)
    assert sea() != "<WaterData>" + WATER
    game.uninstall(root)
    assert sea() == "<WaterData>" + WATER and not list((root / "mods").glob("*RealWorld2GTA*"))
    assert all((root / p).read_bytes() == data for p, data in before.items())                # nothing of the game was touched


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            start = time.time()
            with tempfile.TemporaryDirectory() as t:
                test(Path(t))
            print(f"ok {name} {time.time() - start:.1f}s")
