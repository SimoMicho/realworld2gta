"""Checks of the living world files on a small synthetic town.     usage: python tests/test_life.py

`check(w)` also works on a real `World` whose `layers` are set.
"""
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fivefury import jenk_hash, read_ymap  # noqa: E402
from fivefury.ynd import read_ynd  # noqa: E402
from fivefury.ynv import read_ynv  # noqa: E402

from rw2gta import life, navmesh, traffic  # noqa: E402
from rw2gta.export import ORIGIN  # noqa: E402
from rw2gta.world import Area, Building, Feature, Road, World  # noqa: E402


def town(lat=46.19, lon=-123.83, half=330.0) -> World:
    """Streets every 110 m on a slope, an alley, a one-way street, a park, a pond, houses and a car park."""
    w = World.around(lat, lon, 2 * half)
    n = 133
    w.dem_step = 2 * half / (n - 1)
    gx, gy = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    w.dem = 12 + 0.04 * gx + 3 * np.sin(gy / 60)
    grid = np.arange(-275.0, 276.0, 110.0)
    for i, at in enumerate(grid):
        for k in (0, 1):
            pts = np.array([(at, c)[::1 if k == 0 else -1] for c in (-half, *grid, half)], float)
            ends = [(f"{i}/{j}" if k == 0 else f"{j}/{i}", (c + half) / (2 * half)) for j, c in enumerate(grid)]
            cls = "secondary" if i == 2 else "residential"
            w.roads.append(Road(f"r{k}{i}", pts, cls, 11.0 if i == 2 else 8.0, 2, i == 4 and k == 0, connectors=ends))
    w.roads.append(Road("alley", np.array([(-275.0, -30.0), (-165.0, -30.0)]), "service", 4.5, 1, False))
    for r in w.roads[:2]:
        r.connectors.append(("a" + r.id, 0.5))
    streets = unary_union([LineString(r.line).buffer(r.width / 2, cap_style="flat") for r in w.roads]).intersection(w.extent)
    walks = unary_union([LineString(r.line).buffer(r.width / 2 + 2.2) for r in w.roads if r.cls != "service"])
    w.water = shapely.Point(110, 110).buffer(30)
    w.areas = [Area(box(60, 60, 160, 160), "park"), Area(box(-160, 60, -65, 160), "parking")]
    for x in np.arange(-300.0, 301.0, 27.5):
        for y in np.arange(-300.0, 301.0, 27.5):
            lot = box(x - 6, y - 5, x + 6, y + 5)
            if not (lot.buffer(3).intersects(streets) or any(a.poly.intersects(lot) for a in w.areas)):
                w.buildings.append(Building(f"b{x}{y}", lot, 6.0, 2, "house", True))
    w.features = [Feature(-55 + 6, -55 + 6, "traffic_signals"), Feature(100, 70, "tree"), Feature(80, 62, "bench")]
    ground = w.extent.difference(streets).difference(w.water)
    w.layers = {"road": streets, "sidewalk": walks.intersection(ground),
                "grass": w.areas[0].poly.difference(walks).difference(w.water),
                "concrete": ground.difference(walks).difference(w.areas[0].poly), "seabed": w.water}
    return w


def memory(data: bytes):
    """Unpacked system memory of a resource file and the limits of its pages."""
    magic, _, flags, _ = struct.unpack_from("<4sIII", data)
    assert magic == b"RSC7"
    mem, base = zlib.decompress(data[16:], -15), 0x2000 << (flags & 15)
    sizes = [base * mul for shift, mask, mul in ((4, 1, 16), (5, 3, 8), (7, 15, 4), (11, 63, 2), (17, 127, 1))
             for _ in range(flags >> shift & mask)]
    sizes += [base >> k + 1 for k in range(4) if flags >> 24 + k & 1]
    ends = np.cumsum(sizes)
    assert ends[-1] == len(mem), "page flags describe the file size"
    return mem, ends


def block(mem, ends, pointer, size) -> bytes:
    """Bytes behind a pointer, which must lie inside one page."""
    assert pointer >> 28 == 5, hex(pointer)
    at = pointer & 0x0FFFFFFF
    page = np.searchsorted(ends, at, side="right")
    assert at + size <= ends[page], f"block of {size} bytes at {at:#x} crosses a page"
    return mem[at:at + size]


def check_ynd(files) -> str:
    nodes, crossings = {}, 0
    for fn, data in files.items():
        mem, ends = memory(data)
        count = struct.unpack_from("<I", mem, 0x18)[0]
        links, = struct.unpack_from("<I", mem, 0x30)
        assert struct.unpack_from("<I", mem)[0] == 0x406203D0
        for at, size in ((0x08, 16), (0x10, 40 * count), (0x28, 8 * links)):
            block(mem, ends, struct.unpack_from("<Q", mem, at)[0], size)
        junctions, heights = struct.unpack_from("<II", mem, 0x60)
        if junctions:
            for at, size in ((0x38, 12 * junctions), (0x40, heights), (0x50, 8 * junctions)):
                block(mem, ends, struct.unpack_from("<Q", mem, at)[0], size)
        y = read_ynd(data)
        area = int(fn[5:-4])
        assert len(y.nodes) == count and [n.node_id for n in y.nodes] == list(range(count))
        for n in y.nodes:
            cx, cy = ((v + 8192) // 512 for v in (n.position.x, n.position.y))
            assert n.area_id == area == cy * 32 + cx, "node in the file of its cell"
            nodes[n.area_id, n.node_id] = n
    pairs = {}
    for k, n in nodes.items():
        assert n.links
        if len(n.links) == 1 and int(n.special) != 10:       # anything else at a dead end made the game hang
            l = n.links[0]
            assert (l.lanes_to_other_node, l.lanes_from_other_node) == (1, 1) and int(n.state_flags) & 144 == 144
        for l in n.links:
            other = nodes[l.area_id, l.node_id]     # raises if the target does not exist
            pairs[k, (l.area_id, l.node_id)] = l
            real = math.dist((n.position.x, n.position.y, n.position.z), (other.position.x, other.position.y, other.position.z))
            assert abs(l.link_length - real) <= 1.01 or real > 255
    for (a, b), l in pairs.items():
        back = pairs[b, a]
        assert (l.lanes_to_other_node, l.lanes_from_other_node) == (back.lanes_from_other_node, back.lanes_to_other_node)
        crossings += int(nodes[a].special) == 10
    cars = [k for k, n in nodes.items() if int(n.special) != 10]
    new = {k: i for i, k in enumerate(cars)}
    drive = [(new[a], new[b]) for (a, b), l in pairs.items() if a in new and l.lanes_to_other_node]
    parts = np.bincount(traffic.components(len(cars), drive))
    assert parts.min() >= 6, "every car can leave and come back"
    return f"{len(files)} files, {len(cars)} car nodes, {len(pairs)} links, {crossings // 2} crossings, networks {sorted(parts.tolist())[::-1]}"


def check_ynv(files, w) -> str:
    rings, edges = {}, {}
    road, walls = w.layers["road"], unary_union([b.poly for b in w.buildings])
    for fn, data in files.items():
        cx, cy = (int(v) // 3 for v in fn[8:-5].split("]["))
        area, corner = cx + 100 * cy, np.array((cx * 150.0 - 6000, cy * 150.0 - 6000))
        mem, ends = memory(data)
        assert struct.unpack_from("<I", mem)[0] == navmesh.VFT["root"]

        def head(at, size):
            return block(mem, ends, struct.unpack_from("<Q", mem, at)[0], size)

        def array(at, item):
            """Contents of the aiSplitArray behind a root offset."""
            _, _, n, _, parts, _, count, _, _, _ = struct.unpack("<IIIIQQIIII", head(at, 48))
            table = block(mem, ends, parts, 16 * count)
            out = b"".join(block(mem, ends, p, item * c) for p, c in struct.iter_unpack("<QI4x", table))
            assert len(out) == n * item
            return out

        vertices, index = np.frombuffer(array(0x70, 6), "<u2"), np.frombuffer(array(0x80, 2), "<u2")
        links, raw = np.frombuffer(array(0x88, 8), "<u4").reshape(-1, 2), np.frombuffer(array(0x118, 48), "<u2").reshape(-1, 24)
        areas = struct.unpack_from("<32I", mem, 0x98)[:struct.unpack_from("<I", mem, 0x94)[0]]
        low = np.array(struct.unpack_from("<3f", head(0x120, 96)))
        assert np.array_equal(low[:2], corner)
        v = vertices.reshape(-1, 3) / 65535.0 * struct.unpack_from("<3f", mem, 0x60) + low
        assert len(index) == len(links) and index.max() < len(v)
        for i, p in enumerate(raw):
            n, first = p[1] >> 5, p[2]
            assert p[3] == area and 3 <= n <= navmesh.MAX_VERTS
            q = rings[area, i] = v[index[first:first + n]]
            u = np.roll(q, -1, 0) - q
            turn = u[:, 0] * np.roll(u[:, 1], -1) - u[:, 1] * np.roll(u[:, 0], -1)
            assert (turn > -0.02 * np.hypot(u[:, 0], u[:, 1]) - 0.02).all(), "convex, counter-clockwise"
            for k in range(n):
                word, again = map(int, links[first + k])
                target = areas[word & 31], word >> 5 & 0x7FFF
                assert again & 0xFFFFF == word and (again >> 23 & 1) == (target != navmesh.NOTHING and target[0] != area)
                edges[area, i, k] = target
        assert not read_ynv(data).validate()
    shared = 0
    for (area, i, k), target in edges.items():
        if target == navmesh.NOTHING:
            continue
        a, b = rings[area, i][k], rings[area, i][(k + 1) % len(rings[area, i])]
        q = rings[target]                       # raises if the neighbour does not exist
        d = np.linalg.norm(q - b, axis=1) + np.linalg.norm(np.roll(q, -1, 0) - a, axis=1)
        assert edges[(*target, int(d.argmin()))] == (area, i) and d.min() < 0.1, "neighbour knows the same edge"
        shared += 1
    inner = shapely.polygons([shapely.linearrings(q[:, :2] - ORIGIN[:2]) for q in rings.values()])
    assert shapely.area(shapely.intersection(inner, walls)).sum() < 1.0, "nobody walks through walls"
    covered = shapely.area(shapely.intersection(inner, road)).sum() / road.area
    assert covered > 0.9
    return f"{len(files)} files, {len(rings)} polygons, {shared} of {len(edges)} edges connected, {covered:.0%} of the roads covered"


def check_props(files, w) -> str:
    count, cars = 0, 0
    walls = unary_union([b.poly for b in w.buildings])
    known = {jenk_hash(n) & 0xFFFFFFFF for n in life.MODELS}
    for fn, data in files.items():
        memory(data)
        m = read_ymap(data)
        assert {int(e.archetype_name) & 0xFFFFFFFF for e in m.entities} <= known
        xyz = np.array([(e.position.x, e.position.y, e.position.z) for e in [*m.entities, *m.car_generators]]) - ORIGIN
        lo, hi = m.entities_extents_min, m.entities_extents_max
        g = xyz + ORIGIN
        assert (g > (lo.x, lo.y, lo.z)).all() and (g < (hi.x, hi.y, hi.z)).all()
        pts = shapely.points(xyz[:, :2])
        assert not shapely.contains(w.layers["road"], pts).any(), "on a road"
        assert not shapely.contains(walls, pts).any(), "in a building"
        assert not shapely.contains(w.water, pts).any(), "in water"
        assert (np.abs(xyz[:, 2] - life.surface_of(w)(xyz[:, 0], xyz[:, 1])) < 0.8).all(), "on the ground"
        count, cars = count + len(m.entities), cars + len(m.car_generators)
    return f"{len(files)} files, {count} props, {cars} parked cars"


def check_grass(files, w) -> str:
    """Reads the bytes itself: positions are 16 bit steps within the box of a batch."""
    from fivefury.meta.defs import meta_name
    count, most, lists = 0, 0, meta_name("rage__fwGrassInstanceListDef") & 0xFFFFFFFF
    walls = unary_union([b.poly for b in w.buildings])
    for data in files.values():
        memory(data)
        raw = zlib.decompress(data[16:], -15)
        at = struct.unpack_from("<Q", raw, 0x30)[0] & 0xFFFFFFF
        blocks = [struct.unpack_from("<IIQ", raw, at + 16 * i) for i in range(struct.unpack_from("<H", raw, 0x4C)[0])]
        for kind, size, start in blocks:
            for o in range(start & 0xFFFFFFF, (start & 0xFFFFFFF) + size, 96) if kind == lists else ():
                box = np.array(struct.unpack_from("<8f", raw, o))
                where, n = struct.unpack_from("<QH", raw, o + 72)
                first = (blocks[(where & 0xFFF) - 1][2] & 0xFFFFFFF) + (where >> 12)
                q = np.frombuffer(raw, dtype=[("p", "<u2", 3), ("rest", "u1", 10)], count=n, offset=first)["p"] / 65535
                xyz = box[:3] + q * (box[4:7] - box[:3]) - ORIGIN
                pts = shapely.points(xyz[:, :2])
                for bad in (w.layers["road"], walls, w.water):
                    assert not shapely.contains(bad, pts).any()
                assert (np.abs(xyz[:, 2] - life.surface_of(w)(xyz[:, 0], xyz[:, 1])) < 0.15).all(), "on the ground"
                count, most = count + n, max(most, n)
    assert count > 1000 and most < 1024
    return f"{len(files)} files, {count} plants"


def check(w):
    files = life.build(w, None, "town")
    assert files == life.build(w, None, "town"), "same input, same bytes"
    kind = lambda end: {k: v for k, v in files.items() if k.endswith(end)}
    print("ynd ", check_ynd(kind(".ynd")))
    print("ynv ", check_ynv(kind(".ynv"), w))
    grown = {k: v for k, v in files.items() if "_grass_" in k}
    print("ymap", check_props({k: v for k, v in kind(".ymap").items() if k not in grown}, w))
    print("grass", check_grass(grown, w))
    return files


if __name__ == "__main__":
    made = check(town())
    assert "town_cars.ymap" in made
    for switch, end in (("ynd", ".ynd"), ("ynv", ".ynv"), ("cars", "_cars.ymap"), ("grass", ".ymap")):
        life.DISABLED = {"props", "cars", "ynd", "ynv", "grass"} - {switch}
        only = life.build(town(), None, "town")
        assert only and all(k.endswith(end) for k in only), switch
    print("ok")
