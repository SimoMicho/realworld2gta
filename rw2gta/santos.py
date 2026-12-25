"""Room for a map as large as the game's own: it lies where Los Santos is, and Los Santos is hidden while it is installed.

Nothing of the game is changed. The pack of the map holds empty files with the names of the game's placements (.ymap), collision (.ybn),
walking mesh (.ynv) and traffic paths (.ynd). The game takes the file of the last pack, so its own are not used. Without the pack
everything is back. The names come from `assets/index/santos.txt.xz`, made by `tools/index_santos.py`; there is nothing else of the game in it.
"""
from __future__ import annotations

import functools
import lzma
import math
import re
from pathlib import Path

import numpy as np

SEA = (6300.0, -1500.0, 0.0)        # empty ocean east of Los Santos, inside the grids for walking (-6000..9000) and traffic (-8192..8192)
MIDDLE = (1500.0, 1500.0, 0.0)      # the middle of both grids, a multiple of 300 m like SEA
BESIDE = 3600.0                     # widest map that fits into that ocean
DEEP = -150.0                       # height of what little the empty files hold
CORNER = (-7900.0, -7900.0, DEEP)


@functools.cache
def names() -> tuple[str, ...]:
    data = (Path(__file__).parent / "assets/index/santos.txt.xz").read_bytes()
    return tuple(lzma.decompress(data).decode("ascii").split("\n"))


def _collision() -> bytes:
    """One triangle far away from everything. A collision without any would be an odd file."""
    from fivefury import BoundMaterial, Vector3, Ybn, build_bound_from_triangles
    x, y, z = CORNER
    a, b, c = Vector3(x, y, z), Vector3(x + 1, y, z), Vector3(x, y + 1, z)
    return Ybn.from_bound(build_bound_from_triangles([(a, b, c)], materials=[BoundMaterial()], triangle_material_indices=[0])).to_bytes()


def _placements(name: str) -> bytes:
    from fivefury import Vector3, Ymap
    ymap, at = Ymap(name=name), Vector3(*CORNER)
    ymap.build(auto_flags=True)
    ymap.entities_extents_min = ymap.entities_extents_max = ymap.streaming_extents_min = ymap.streaming_extents_max = at
    return ymap.to_bytes()


def _walking(cells) -> dict[str, bytes]:
    """A single small triangle in each cell, where nobody gets."""
    from . import navmesh
    xyz, polys, members = [], [], {}
    for cx, cy in cells:
        x, y = (navmesh.GRID_MIN + (c + 0.5) * navmesh.CELL for c in (cx, cy))
        n = len(xyz)
        xyz += [(x, y, DEEP), (x + 1, y, DEEP), (x, y + 1, DEEP)]
        members[cx, cy] = [len(polys)]
        polys.append(((n, n + 1, n + 2), "nobody"))
    return navmesh.files(navmesh.Part(np.array(xyz, float), polys, members, {}))


def _paths(areas) -> dict[str, bytes]:
    """Two nodes in each cell, switched off and linked with each other."""
    from fivefury import Vector3
    from fivefury.ynd import YndLink, YndNetwork, YndNode, YndNodeStateFlags, get_ynd_area_bounds
    nodes = []
    for area in areas:
        b, n = get_ynd_area_bounds(area), len(nodes)
        x, y = (b.min_x + b.max_x) / 2, (b.min_y + b.max_y) / 2
        for k in (0, 1):
            nodes.append(YndNode(node_id=n + k, key=n + k, position=Vector3(x + 20 * k, y, DEEP), dead_endness=7,
                                 state_flags=YndNodeStateFlags.SWITCHED_OFF | YndNodeStateFlags.SWITCHED_OFF_ORIGINAL | YndNodeStateFlags.NO_GPS,
                                 links=[YndLink(target_key=n + 1 - k, lanes_to_other_node=1, lanes_from_other_node=1, distance=20)]))
    return {f"nodes{y.area_id}.ynd": y.to_bytes() for y in YndNetwork.from_nodes(nodes).build_ynds()}


def hide(stream: Path, out: Path) -> int:
    """Write an empty file into `out` for every name of the game that the map in `stream` does not use itself. Returns how many."""
    from . import navmesh
    have, todo = {f.name for f in stream.iterdir()}, {".ymap": [], ".ybn": [], ".ynv": [], ".ynd": []}
    for n in names():
        if n not in have:
            todo[n[n.rindex("."):]].append(n)
    solid = _collision()
    for n in todo[".ybn"]:
        (out / n).write_bytes(solid)
    for n in todo[".ymap"]:
        (out / n).write_bytes(_placements(n[:-5]))
    cells = [tuple(int(v) // 3 for v in re.findall(r"\d+", n)) for n in todo[".ynv"]]
    last = int((8190 - navmesh.GRID_MIN) // navmesh.CELL)    # beyond, the boxes of such a file do not fit into 16 bits; open sea anyway
    more = _walking([(x, y) for x, y in cells if x < last and y < last]) | _paths([int(n[5:-4]) for n in todo[".ynd"]])
    for n, data in more.items():
        (out / n).write_bytes(data)
    return len(todo[".ybn"]) + len(todo[".ymap"]) + len(more)


def water(xml: str, side: int = 500) -> str:
    """The game's list of water with nothing but the sea, over all of the area it describes: no lakes on hills, no gaps where land was."""
    part = re.search(r"<WaterQuads>(.*?)</WaterQuads>", xml, re.S)
    items = re.findall(r"<Item>.*?</Item>", part[1], re.S) if part else []
    value = lambda item, key: float(re.search(rf'<{key} value="([-\d.eE+]+)"', item)[1])
    sea = [i for i in items if value(i, "z") == 0 and value(i, "Type") == 0 and not re.search(r'<IsInvisible value="true"', i)]
    if not sea:
        raise ValueError("The list of water of this game has an unknown form.")
    x0, y0 = (int(min(value(i, k) for i in items)) for k in ("minX", "minY"))
    x1, y1 = (int(max(value(i, k) for i in items)) for k in ("maxX", "maxY"))
    out = []
    for x in range(x0, x1, side):
        for y in range(y0, y1, side):
            item = sea[0]
            for key, v in (("minX", x), ("maxX", min(x + side, x1)), ("minY", y), ("maxY", min(y + side, y1))):
                item = re.sub(rf'<{key} value="[^"]*"', f'<{key} value="{v}"', item)
            out.append(item)
    xml = xml[:part.start(1)] + "\n    " + "\n    ".join(out) + "\n  " + xml[part.end(1):]
    for key in ("CalmingQuads", "WaveQuads"):                # the plugin calms the sea; waves of the old coast would cross the map
        xml = re.sub(rf"(<{key}>).*?(</{key}>)", r"\1\n  \2", xml, flags=re.S)
    return xml


def heights(data: bytes, info: dict) -> bytes:
    """The game's coarse list of the lowest and highest point everywhere, for a map in the place of Los Santos. The game looks there for what can
    get shadows. With the hills of Los Santos in it, all shadows of a lower map come and go with every turn of the camera."""
    from fivefury.heightmap import build_heightmap_bytes, read_heightmap
    if "chart" not in info:
        return data
    try:
        h = read_heightmap(data)
    except ValueError:                                       # another form: rather poor shadows than no map
        return data
    b, (west, north, size) = h.bounds, info["chart"]
    low, high = info.get("heights") or (0.0, info["spawn"][2] + 120.0)         # maps made before 0.8.3 do not say
    most = {1: 255, 2: 65535}[int(h.cell_format)]
    code = lambda z: min(max((z - b.min_z) / (b.max_z - b.min_z), 0.0), 1.0) * most
    wide, tall = (b.max_x - b.min_x) / h.columns, (b.max_y - b.min_y) / h.rows
    lowest, highest = math.floor(code(low - 5)), max(1, math.ceil(code(high + 5)))
    lows, highs = [0] * (h.columns * h.rows), [0] * (h.columns * h.rows)        # nothing: how the game writes open sea
    for r in range(h.rows):
        for c in range(h.columns):
            x, y = b.min_x + c * wide, b.min_y + r * tall
            if x + wide > west and x < west + size and y + tall > north - size and y < north:
                lows[r * h.columns + c], highs[r * h.columns + c] = lowest, highest
    h.minimum_cells, h.maximum_cells = lows, highs
    return build_heightmap_bytes(h, byte_order=h.source_byte_order)
