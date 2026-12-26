"""Pedestrian navigation mesh (.ynv), one file per 150 m cell of the game's grid.

The walkable ground is cut into faces by one shared set of lines (sidewalk and road edges,
building footprints, a regular grid that contains the cell borders), so neighbouring faces
always meet in identical edges, also across files. Faces are triangulated and merged into
convex polygons. The binary layout follows CodeWalker's NavMesh classes; flag meanings and
derived values (centre bytes, size classes) were measured on vanilla files.
"""
from __future__ import annotations

import dataclasses
import heapq
import math
import struct

import numpy as np
import shapely
from shapely.geometry import LineString

from . import climate, rsc, special, supports
from .traffic import cover

CELL, GRID_MIN, GRID_N = 150.0, -6000.0, 100
STEP = 15.0               # lines of the regular grid, so that polygons follow the terrain
SNAP = 0.05
BODY = 0.35               # half the width of a pedestrian
MAX_VERTS = 8
NOTHING = 0x3FFF, 0x7FFF  # area and polygon id of "no neighbour"
PAVEMENT, STEEP = 4, 64                             # PolyFlags0, with 1 = small, 2 = large
SPAWN, ROAD, BORDER = 1 << 9, 1 << 10, 1 << 11      # PolyFlags1, density in bits 14-16
DENSITY = {"sidewalk": 1, "busy": 3}   # how many people appear, as in the game itself: 1 in suburbs, 3 at shops, 0 off the pavement
VFT = {"root": 0x4061E7E8, "vertices": 0x4061E8F8, "indices": 0x4061E8D8, "edges": 0x4061E8E8, "polys": 0x4061E8C8}


# ---------------------------------------------------------------- geometry

def _posts(w):
    """Pillars and stair cores of buildings that people can walk below."""
    made = getattr(w, "building_plans", None)
    solid = (supports.footprints(made[1]) if made else []) + special.solid_footprints(w)
    return [p.buffer(BODY, join_style="mitre") for p in solid]


def _faces(w, origin):
    """Non-overlapping walkable faces in local coordinates with their ground class."""
    walks, drive = cover(w, "sidewalk"), cover(w, "drive")
    closed = walks.buffer(3.0, join_style="mitre").buffer(-3.0, join_style="mitre")
    ground = {"sidewalk": walks.union(drive.intersection(closed)),       # pavements run on across driveways
              "road": cover(w, "road"), "grass": cover(w, *climate.WILD),
              "concrete": cover(w, "concrete", "paving", "parking", "lot", "drive", "turf", "turf_dark", "track_red", "track_blue", "track_grey", "chalk", "chalk_yellow")}
    names = [n for n, g in ground.items() if not g.is_empty]
    walls = shapely.union_all([b.poly.buffer(BODY, join_style="mitre", mitre_limit=2.0) for b in w.buildings
                               if b.min_height < 2.0] + _posts(w)) if w.buildings else None
    area = w.extent.buffer(-1.0)
    lines = [area.boundary]
    if walls is not None:
        lines.append(walls.simplify(0.25).boundary)
    lines += [ground[n].simplify(0.3).boundary for n in names]
    x0, y0, x1, y1 = area.bounds
    for axis, lo, hi in ((0, x0, x1), (1, y0, y1)):
        first = math.ceil((lo + origin[axis] - GRID_MIN) / STEP)
        last = math.floor((hi + origin[axis] - GRID_MIN) / STEP)
        for v in (GRID_MIN + np.arange(first, last + 1) * STEP - origin[axis]):
            lines.append(LineString([(v, y0), (v, y1)] if axis == 0 else [(x0, v), (x1, v)]))
    net = shapely.union_all(shapely.set_precision(np.array(lines, dtype=object), SNAP), grid_size=SNAP)
    faces = shapely.get_parts(shapely.polygonize([net]))
    faces = faces[shapely.area(faces) > 0.02]
    probe = shapely.point_on_surface(faces)
    ground["sidewalk"] = ground["sidewalk"].difference(ground["road"])
    kind = np.full(len(faces), "", dtype=object)
    for n in reversed(names):
        shapely.prepare(ground[n])
        kind[shapely.contains(ground[n], probe)] = n
    if walls is not None:
        shapely.prepare(walls)
        kind[shapely.contains(walls, probe)] = ""
    kind[~shapely.contains(area, probe)] = ""
    parks = shapely.union_all([a.poly for a in w.areas if a.cls in ("park", "garden", "playground", "pedestrian")])
    if not parks.is_empty:
        shapely.prepare(parks)
        kind[(kind == "concrete") & shapely.contains(parks, probe)] = "sidewalk"      # paths and squares, not the lawn
    shops = [b.poly for b in w.buildings if b.kind in ("commercial", "office", "civic", "apartments")]
    if shops:
        near = np.unique(shapely.STRtree(shops).query(probe, predicate="dwithin", distance=30.0)[0])
        near = near[kind[near] == "sidewalk"]
        kind[near] = "busy"
    keep = kind != ""
    return faces[keep], kind[keep]


def _merge(tris, xyz):
    """Join the triangles of one face into convex, nearly flat polygons, longest shared edge first."""
    polys = {i: tuple(t) for i, t in enumerate(tris)}
    if len(polys) == 1:
        return list(polys.values())
    owner: dict[tuple[int, int], int] = {}
    for i, t in polys.items():
        for k in range(3):
            owner[t[k], t[(k + 1) % 3]] = i
    heap = [(-float(np.hypot(*(xyz[a][:2] - xyz[b][:2]))), a, b) for a, b in owner if a < b and (b, a) in owner]
    heapq.heapify(heap)
    p = {v: tuple(map(float, xyz[v])) for t in tris for v in t}

    def turn(a, b, c):
        (ax, ay, _), (bx, by, _), (cx, cy, _) = p[a], p[b], p[c]
        return (bx - ax) * (cy - by) - (by - ay) * (cx - bx)

    while heap:
        _, a, b = heapq.heappop(heap)
        i, j = owner[a, b], owner[b, a]
        if i == j or len(polys[i]) + len(polys[j]) - 2 > MAX_VERTS:
            continue
        s, t = polys[i], polys[j]
        s = s[s.index(b):] + s[:s.index(b)]        # b ... a
        t = t[t.index(a):] + t[:t.index(a)]        # a ... b
        ring = s + t[1:-1]
        n = len(ring)
        if len(set(ring)) != n or any(turn(ring[k - 1], ring[k], ring[(k + 1) % n]) < -1e-7 for k in range(n)):
            continue
        q = np.array([p[v] for v in ring])
        q = q - q.mean(0)
        plane, *_ = np.linalg.lstsq(np.column_stack((q[:, :2], np.ones(n))), q[:, 2], rcond=None)
        if np.abs(q[:, :2] @ plane[:2] + plane[2] - q[:, 2]).max() > 0.12:
            continue
        polys[i] = ring
        del polys[j]
        for k in range(n):
            owner[ring[k], ring[(k + 1) % n]] = i
    return list(polys.values())


def polygons(w, surface, origin):
    """(vertices in GTA coordinates, list of (vertex ids counter-clockwise, ground class))."""
    faces, kinds = _faces(w, origin)
    if not len(faces):
        return np.zeros((0, 3)), []
    # shapely.constrained_delaunay_triangles never adds points, so shared edges stay identical
    parts, at = shapely.get_parts(shapely.constrained_delaunay_triangles(faces), return_index=True)
    c = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
    ids = np.round(c.reshape(-1, 2) / SNAP).astype(np.int64)
    uniq, inv = np.unique(ids, axis=0, return_inverse=True)
    xy = uniq * SNAP
    z = np.asarray(surface(xy[:, 0], xy[:, 1]), float)
    xyz = np.column_stack((xy, z)) + origin
    tris = inv.reshape(-1, 3)
    a, b, d = (xyz[tris[:, k]] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    tris[area < 0] = tris[area < 0][:, ::-1]
    ok = np.abs(area) > 1e-9
    tris, at = tris[ok], at[ok]
    out = []
    cuts = np.flatnonzero(np.diff(at)) + 1
    for group, face in zip(np.split(tris, cuts), np.split(at, cuts)):
        out += [(ring, kinds[face[0]]) for ring in _merge([tuple(map(int, t)) for t in group], xyz)]
    return xyz, _tidy(out, xyz)


def _area(q):
    x, y = q[:, 0] - q[0, 0], q[:, 1] - q[0, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _tidy(polys, xyz):
    """Remove slivers' leftovers: islands too small to stand on."""
    edges = _edge_owners(polys)
    parent = list(range(len(polys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), i in edges.items():
        j = edges.get((b, a))
        if j is not None:
            parent[find(i)] = find(j)
    size: dict[int, float] = {}
    for i, (ring, _) in enumerate(polys):
        size[find(i)] = size.get(find(i), 0.0) + _area(xyz[list(ring)])
    return [p for i, p in enumerate(polys) if size[find(i)] > 12.0]


def _edge_owners(polys):
    return {(ring[k], ring[(k + 1) % len(ring)]): i for i, (ring, _) in enumerate(polys) for k in range(len(ring))}


# ---------------------------------------------------------------- binary

class _Pages:
    """Collects blocks and packs them into equal memory pages without splitting any."""

    def __init__(self, root: int):
        self.blocks = [bytearray(root)]
        self.links: list[tuple[int, int, int]] = []

    def add(self, data) -> int:
        self.blocks.append(bytearray(data))
        return len(self.blocks) - 1

    def link(self, block: int, offset: int, target: int):
        self.links.append((block, offset, target))

    def build(self, version: int) -> bytes:
        size = lambda b: (len(b) + 15) & ~15
        table = self.add(16 + 16 * 128)          # page table the game fills in
        self.link(0, 8, table)
        page = max(rsc.PAGE, 1 << (max(map(size, self.blocks)) - 1).bit_length())
        while sum(map(size, self.blocks)) > page * 24:
            page *= 2
        used, where = [size(self.blocks[0])], {0: 0}
        for i in sorted(range(1, len(self.blocks)), key=lambda i: (-size(self.blocks[i]), i)):
            need = size(self.blocks[i])
            p = next((p for p, u in enumerate(used) if u + need <= page), len(used))
            if p == len(used):
                used.append(0)
            where[i] = p * page + used[p]
            used[p] += need
        self.blocks[table][8] = len(used)
        for block, offset, target in self.links:
            struct.pack_into("<Q", self.blocks[block], offset, 0x50000000 + where[target])
        out = bytearray(page * len(used))
        for i, b in enumerate(self.blocks):
            out[where[i]:where[i] + len(b)] = b
        return rsc._rsc7(version, bytes(out), rsc._pages(page, len(used)))


def _list(m: _Pages, vft: int, data: bytes, item: int) -> int:
    """aiSplitArray: items in parts of at most 16 KB."""
    per, n = 0x4000 // item, len(data) // item
    starts = range(0, n, per)
    parts = m.add(bytes(16 * len(starts)))
    for k, s in enumerate(starts):
        chunk = data[s * item:(s + per) * item]
        m.link(parts, 16 * k, m.add(chunk))
        struct.pack_into("<I", m.blocks[parts], 16 * k + 8, len(chunk) // item)
    head = m.add(struct.pack("<IIIIQQIIII", vft, 1, n, 0, 0, 0, len(starts), 0, 0, 0))
    m.link(head, 0x10, parts)
    m.link(head, 0x18, m.add(struct.pack(f"<{len(starts)}I", *starts)))
    return head


def _box(lo, hi):
    return [f(v * 4) for a, b in zip(lo, hi) for f, v in ((math.floor, a), (math.ceil, b))]


def _sector(m: _Pages, lo, hi, boxes, depth, tally) -> int:
    """Quadtree of three levels; the odd zero heights of two children are what vanilla files contain."""
    nan, box = float("nan"), _box(lo, hi)
    s = m.add(struct.pack("<8f6h5QIII", *lo, nan, *hi, nan, *box, *([0] * 8)))
    tally[0] += 96
    if depth == 0:
        ids = np.flatnonzero((boxes[:, 1] >= box[0]) & (boxes[:, 0] <= box[1])
                             & (boxes[:, 3] >= box[2]) & (boxes[:, 2] <= box[3]))
        d = m.add(struct.pack("<IIQQHHI", 0, 0, 0, 0, len(ids), 0, 0))
        if len(ids):
            m.link(d, 8, m.add(ids.astype("<u2").tobytes()))
        m.link(s, 0x2C, d)
        tally[0] += 32 + 2 * len(ids)
        return s
    mid = [(a + b) / 2 for a, b in zip(lo, hi)]
    quads = (mid, hi), ((mid[0], lo[1], 0.0), (hi[0], mid[1], 0.0)), (lo, mid), ((lo[0], mid[1], 0.0), (mid[0], hi[1], 0.0))
    for k, (a, b) in enumerate(quads):
        m.link(s, 0x34 + 8 * k, _sector(m, a, b, boxes, depth - 1, tally))
    return s


def _cell_file(cx, cy, members, polys, xyz, edges, place, beyond) -> bytes:
    area = cx + cy * GRID_N
    used = np.unique([v for i in members for v in polys[i][0]])
    local = {int(v): k for k, v in enumerate(used)}
    if len(used) > 0xFFFF or sum(len(polys[i][0]) for i in members) > 0xFFFF or len(members) >= NOTHING[1]:
        raise ValueError(f"navmesh cell {cx},{cy} is too detailed")
    pts = xyz[used]
    lo = (GRID_MIN + cx * CELL, GRID_MIN + cy * CELL, float(np.float32(pts[:, 2].min())))
    hi = (lo[0] + CELL, lo[1] + CELL, float(np.float32(max(pts[:, 2].max(), lo[2] + 0.5))))
    span = np.subtract(hi, lo)
    vertices = np.clip(np.round((pts - lo) / span * 65535), 0, 65535).astype("<u2").tobytes()
    areas = [area, NOTHING[0], area - GRID_N, area - 1, area + 1, area + GRID_N]
    slot = {a: k for k, a in enumerate(areas)}
    indices, links, body, boxes = [], [], bytearray(), []
    for i in members:
        ring, kind = polys[i]
        q = xyz[list(ring)]
        size, border, n = _area(q), False, len(ring)
        for k in range(n):
            back = ring[(k + 1) % n], ring[k]
            j = edges.get(back)
            other, poly = place[j] if j is not None else beyond.get(back, NOTHING)
            if other not in slot:                    # polygons meeting in a cell corner
                slot[other] = len(areas)
                areas.append(other)
            word = slot[other] | poly << 5
            outside = other not in (area, NOTHING[0])
            border |= outside
            links += (word, word | outside << 23)
        box = _box(q.min(0), q.max(0))
        boxes.append(box)
        c = q.mean(0)
        centre = [min(255, max(0, int((c[k] * 4 - box[2 * k]) / max(box[2 * k + 1] - box[2 * k], 1) * 255 + 0.5))) for k in (0, 1)]
        u, v = q[1:-1] - q[0], q[2:] - q[0]
        normal = np.cross(u, v).sum(0)
        slope = normal[2] / max(np.linalg.norm(normal), 1e-9)
        flags0 = (1 if size < 2 else 2 if size > 40 else 0) | (PAVEMENT if kind in ("sidewalk", "busy") else 0) | (STEEP if slope < 0.7 else 0)
        flags1 = (ROAD if kind == "road" else SPAWN if slope > 0.95 and kind in DENSITY else 0) | border * BORDER | DENSITY.get(kind, 0) << 14
        body += struct.pack("<4H4I6hIII", flags0, n << 5, len(indices), area, 0, 0, 0, 0, *box, flags1,
                            centre[0] | centre[1] << 8, (len(boxes) - 1) // (0x4000 // 48) << 4)
        indices += [local[v] for v in ring]
    m, tally = _Pages(0x170), [0]
    lists = {"vertices": (0x70, vertices, 6), "indices": (0x80, np.array(indices, "<u2").tobytes(), 2),
             "edges": (0x88, np.array(links, "<u4").tobytes(), 8), "polys": (0x118, bytes(body), 48)}
    for name, (offset, data, item) in lists.items():
        m.link(0, offset, _list(m, VFT[name], data, item))
    m.link(0, 0x120, _sector(m, lo, hi, np.array(boxes), 2, tally))
    root = m.blocks[0]
    struct.pack_into("<II", root, 0, VFT["root"], 1)
    struct.pack_into("<IIII", root, 0x10, 1, 0x00010011, 0, 0)       # content: polygons
    for k in range(4):
        row = [0.0, 0.0, 0.0]
        if k < 3:
            row[k] = 1.0
        struct.pack_into("<3fI", root, 0x20 + 16 * k, *row, 0x7F800001)
    struct.pack_into("<3fI", root, 0x60, *span, 0x7F800001)
    struct.pack_into(f"<II{len(areas)}I", root, 0x90, len(indices), len(areas), *areas)
    struct.pack_into("<4I", root, 0x138, len(used), len(members), area, tally[0] + sum(len(d) for _, d, _ in lists.values()))
    struct.pack_into("<I", root, 0x160, 0x85CB3561)
    return m.build(2)


@dataclasses.dataclass
class Part:
    """The navigation mesh of one block of the map. `rim` is what the blocks beside it need for their links."""
    xyz: np.ndarray
    polys: list
    cells: dict             # (cx, cy): numbers of its polygons
    rim: dict               # edge on a cell border, as whole steps of SNAP from its start to its end: (area, polygon)


def _on_grid(xyz):
    return np.round((xyz[:, :2] - GRID_MIN) / SNAP).astype(np.int64)


def part(w, surface, origin) -> Part:
    """The polygons of the cells inside `w.core`."""
    origin = np.asarray(origin, float)
    xyz, polys = polygons(w, surface, origin)
    middle = np.array([xyz[list(ring)][:, :2].mean(0) for ring, _ in polys]).reshape(-1, 2)
    keep = w.mine(*(middle - origin[:2]).T)
    polys, middle = [p for p, k in zip(polys, keep) if k], middle[keep]
    cells: dict[tuple[int, int], list[int]] = {}
    for i, (cx, cy) in enumerate(np.floor((middle - GRID_MIN) / CELL).astype(int).tolist()):
        if 0 <= cx < GRID_N and 0 <= cy < GRID_N:
            cells.setdefault((cx, cy), []).append(i)
    at, whole, rim = _on_grid(xyz), round(CELL / SNAP), {}
    for (cx, cy), members in cells.items():
        for k, i in enumerate(members):
            ring = polys[i][0]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                if any(at[a, n] == at[b, n] and at[a, n] % whole == 0 for n in (0, 1)):
                    rim[(*at[a].tolist(), *at[b].tolist())] = cx + cy * GRID_N, k
    return Part(xyz, polys, cells, rim)


def files(p: Part, others=()) -> dict[str, bytes]:
    """All .ynv files of a block, linked to the blocks beside it by their `rim`."""
    place = {i: (cx + cy * GRID_N, k) for (cx, cy), m in p.cells.items() for k, i in enumerate(m)}
    edges = {e: i for e, i in _edge_owners(p.polys).items() if i in place}
    at, beyond = _on_grid(p.xyz), {}
    if others:
        for a, b in edges:
            if (b, a) not in edges:
                key = (*at[b].tolist(), *at[a].tolist())
                hit = next((o[key] for o in others if key in o), None)
                if hit is not None:
                    beyond[b, a] = hit
    return {f"navmesh[{cx * 3}][{cy * 3}].ynv": _cell_file(cx, cy, m, p.polys, p.xyz, edges, place, beyond)
            for (cx, cy), m in sorted(p.cells.items())}


def build(w, surface, origin) -> dict[str, bytes]:
    """All .ynv files. `surface(x, y)` gives the ground height in local coordinates."""
    return files(part(w, surface, origin))
