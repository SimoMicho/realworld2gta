"""One block of a map: everything that can be made without knowing the rest of it.

A small map is a single block. A large one is cut into squares of `SIDE` metres that several processes build at the same time, so the
time grows with the area and the memory does not. Every block sees `MARGIN` metres of its surroundings (`World.view`) and
writes its files itself; what comes back is only what the lists of the whole map need.
"""
from __future__ import annotations

import concurrent.futures as cf
import ctypes
import dataclasses
import gc
import math
import multiprocessing
import os
import pickle
import sys
import threading
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box

from . import buildings, climate, decals, export, ground, life, look, navmesh, nature, night, people, preview, rooms, signs, skyline
from .export import Asset
from .mesh import MeshBuilder

TILE = 150.0
SPLIT = 2             # building tiles per ground tile side: details stream and switch in smaller pieces
FOREST = 215.0        # metres from which trees are simple shapes; the game draws its own up to 220
WHOLE = 800.0         # maps up to this size are built in one piece
UNIT = 300.0          # larger ones have sides that are a multiple of this
SIDE = 600.0
MARGIN = 75.0
LARGEST = 6000.0      # no map can be larger: the game has 81,000 places for models, story mode uses about 64,700, and a block has 130 to 165
MOST_MODELS = 16_000
DISTANT = 1500.0      # from this size on, far blocks are drawn as simple models
WEIGHT = 130.0        # megabytes of models to keep loaded around the player
SHIFTS = ((0.0, 0.0), (0.0067, 0.0043), (0.0031, 0.0089))      # metres; for ground.SHIFT, one after the other
LAMPS = 250           # the plugin holds 256 lamps


def tidy(size: float) -> float:
    """The size a map gets: large ones have to fit the grid of the blocks."""
    return size if size <= WHOLE else min(LARGEST, max(UNIT * 3, round(size / UNIT) * UNIT))


def split(tile, n: int = SPLIT):
    """n x n equal parts of a tile."""
    x0, y0, x1, y1 = tile.bounds
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    return [box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(n) for i in range(n)]


def tiles_for(area) -> list:
    """Ground tiles of about 150 m that fill a rectangle."""
    x0, y0, x1, y1 = area.bounds
    nx, ny = max(1, round((x1 - x0) / TILE)), max(1, round((y1 - y0) / TILE))
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    return [box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(ny) for i in range(nx)]


def _rim(w) -> list:
    """The margin around the core, in pieces of about a tile."""
    (x0, y0, x1, y1), (a, b, c, d) = w.extent.bounds, w.core.bounds
    out = []
    for lo, hi, across in ((y0, b, True), (d, y1, True), (x0, a, False), (c, x1, False)):
        if hi - lo > 0.01:
            start, end = (x0, x1) if across else (b, d)
            cuts = np.linspace(start, end, max(1, round((end - start) / TILE)) + 1)
            out += [box(p, lo, q, hi) if across else box(lo, p, hi, q) for p, q in zip(cuts, cuts[1:])]
    return out


def cores(w) -> list:
    """The squares a map is built in."""
    if max(w.x1 - w.x0, w.y1 - w.y0) <= WHOLE:
        return [w.extent]
    cuts = lambda a, b: [*np.arange(a, b - 1, SIDE).tolist(), b]
    xs, ys = cuts(w.x0, w.x1), cuts(w.y0, w.y1)
    return [box(a, b, c, d) for b, d in zip(ys, ys[1:]) for a, c in zip(xs, xs[1:])]


@dataclasses.dataclass
class Job:
    view: object            # World
    name: str               # of the map
    prefix: str             # of all files of this block
    out: Path
    tris: int               # triangles the preview can take
    distant: bool           # with simple models for the distance


@dataclasses.dataclass
class Made:
    """What the map needs to know about a finished block."""
    prefix: str
    placed: list            # export.Placed
    materials: set
    layers: dict            # ground cover inside the block, for traffic and the town map
    lines: list             # for the plugin: people and lamps
    rooms: int
    triangles: int
    far_triangles: int
    reach: float            # metres up to which its models are loaded in full
    pieces: list            # the building tiles, for tests
    nav: Path | None = None
    rim: dict = dataclasses.field(default_factory=dict)


def _reach(stream: Path, prefix: str, area: float, detail: float) -> float:
    """How far a block can be seen in full: dense ones less far, so that about the same amount is loaded everywhere."""
    load = sum(f.stat().st_size for f in stream.glob(f"{prefix}_*.y??")) / 1e6 / (area / 1e6)
    return float(np.clip(1000 * math.sqrt(WEIGHT / math.pi / max(load, 1.0)), max(450.0, detail + 50), 950.0))


def _speck(w, p) -> MeshBuilder:
    """A triangle under the ground: what is drawn while something better is there."""
    mb, z = MeshBuilder(), float(w.height(p.x, p.y)) - 3
    mb.add("dirt", [(p.x, p.y, z), (p.x + 0.1, p.y, z), (p.x, p.y + 0.1, z)], [(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], collide=None)
    return mb


def build(job: Job, progress=lambda *_: None) -> Made:
    """Build a block. If the geometry library gives up on some outline, the block starts again with its grid moved by a few
    millimetres, because an hour of work on all the others would be lost with it."""
    kept = pickle.dumps(job.view, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        for shift in SHIFTS:
            ground.SHIFT = shift
            try:
                return _build(job, progress)
            except shapely.errors.GEOSException as e:
                if shift == SHIFTS[-1]:
                    raise
                print(f"block {job.prefix}: {e}; once more on another grid", file=sys.stderr, flush=True)
                fresh = pickle.loads(kept)
                vars(job.view).clear()
                vars(job.view).update(vars(fresh))
    finally:
        ground.SHIFT = SHIFTS[0]


def _build(job: Job, progress) -> Made:
    """Run every stage for one block and write its files into `out/stream` and `out/work`."""
    w, name, prefix, out = job.view, job.name, job.prefix, Path(job.out)
    stream, work = out / "stream", out / "work"
    work.mkdir(parents=True, exist_ok=True)
    alone = prefix == name
    tiles = tiles_for(w.core)
    g = ground.build(w, tiles, progress, _rim(w))
    parts = [p for t in tiles for p in split(t)]
    near, far = buildings.build(w, parts, progress), buildings.build_lod(w, parts, progress)
    decals.build(w, tiles, g)
    signs.build(w, tiles, g)
    look.shade(w, g, near, far)
    rooms.light(near)
    night.paint([*near, *far])
    assets, coll = [], {}
    for i, t in enumerate(tiles):
        c = (t.centroid.x, t.centroid.y)
        if g[i].parts:
            assets.append(Asset(f"{prefix}_g{i:03d}", g[i], c, 1800.0))
        mine = range(i * SPLIT ** 2, (i + 1) * SPLIT ** 2)
        for k in mine:
            if near[k].parts:
                p = parts[k].centroid
                assets.append(Asset(f"{prefix}_b{k:04d}", near[k], (p.x, p.y), 1200.0, far[k], w.options.detail))
        # the far version is the collision shape; near ones add what one can stand on
        coll[f"{prefix}_c{i:03d}"] = [g[i], *(m for k in mine for m in (near[k], far[k]))]
    export.write_collision(coll, stream, progress, w.origin)
    if not alone:                                            # name signs have pictures of their own in every block
        for a in [a for a in assets if any(m in w.sheets for m, _ in a.mesh.parts)]:
            own = MeshBuilder()
            for key in [k for k in a.mesh.parts if k[0] in w.sheets]:
                own.parts[key] = a.mesh.parts.pop(key)
            assets.append(Asset(a.name.replace("_g", "_s"), own, a.centre, 300.0))
    files = life.block(w, prefix, progress)
    for k, mesh in enumerate(nature.far_trees(w, parts)):
        if mesh.parts:
            p = parts[k].centroid
            assets.append(Asset(f"{prefix}_t{k:04d}", _speck(w, p), (p.x, p.y), 1800.0, mesh, FOREST))
    nav = life.walkable(w, progress)
    export.save(stream, files)

    signed = [a for a in assets if not alone and any(m in w.sheets for m, _ in a.mesh.parts)]
    plain = [a for a in assets if a not in signed]
    placed = export.write_models(plain, f"{name}_tex", stream, progress)
    if signed:
        used = {m for a in signed for m, _ in a.mesh.parts}
        export.write_textures(f"{prefix}_signs", {m: w.sheets[m] for m in sorted(used)}, stream)
        placed += export.write_models(signed, f"{prefix}_signs", stream)
    area, reach = w.core.area, 1800.0
    images = dict(w.sheets) if alone else {f"{prefix}_{m}": v for m, v in w.sheets.items()}
    scene = [*plain, *(dataclasses.replace(a, mesh=_renamed(a.mesh, prefix)) for a in signed)]
    if job.distant:
        reach = _reach(stream, prefix, area, w.options.detail)
        for p in placed:
            p.lod_dist = min(p.lod_dist, reach)
        views = skyline.build(w, prefix)
        # a block reaches further than its tiles: it appears while the last of them are still there
        blocks = [Asset(n, _speck(w, cell.centroid), (cell.centroid.x, cell.centroid.y), 9000.0, mesh, reach - 165.0) for n, cell, mesh, _ in views]
        pictures = {n: picture for n, *_, picture in views}
        export.write_textures(f"{prefix}_far", pictures | {"dirt": _dirt(w)}, stream)
        placed += export.write_models(blocks, f"{prefix}_far", stream)
        scene, images = [dataclasses.replace(b, mesh=b.far, far=None) for b in blocks], pictures
    preview.save_part(w, scene, images, work / f"{prefix}.preview", job.tris)
    made = Made(prefix, placed, {m for a in plain for mesh in (a.mesh, a.far) if mesh for m, _ in mesh.parts} - {rooms.SOLID},
                w.layers if alone else {k: w.layers[k].intersection(w.core) for k in ("sidewalk", "drive", "parking") if k in w.layers},
                rooms.lamps(w, w.origin) + people.lines(w, w.origin), sum(len(p.rooms) for p in w.building_plans[1]),
                sum(a.mesh.triangle_count for a in plain), sum((a.far or a.mesh).triangle_count for a in plain), reach, [])
    if nav is not None:
        made.nav, made.rim = work / f"{prefix}.nav", nav.rim
        made.nav.write_bytes(pickle.dumps(nav, protocol=pickle.HIGHEST_PROTOCOL))
    return made


def _dirt(w):
    from .pipeline import make_texture
    return make_texture("dirt", climate.of(w))[::4, ::4]


def _renamed(mesh: MeshBuilder, prefix: str) -> MeshBuilder:
    out = MeshBuilder()
    out.parts = {(f"{prefix}_{m}", c): v for (m, c), v in mesh.parts.items()}
    return out


def link(nav: Path, rims: list[dict], stream: Path) -> None:
    """Write the navigation mesh of a block, once those beside it are known as well."""
    export.save(stream, navmesh.files(pickle.loads(nav.read_bytes()), rims))
    nav.unlink()


# ---------------------------------------------------------------- several at a time

def _memory() -> float:
    """Free memory in gigabytes."""
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "abcdefg"]
        s = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.b / 1e9
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6
    except (OSError, StopIteration):
        return 8.0


def workers(jobs: int) -> int:
    """Processes to use: one core stays free for the person at the computer, and each gets two and a half gigabytes: Paris takes two."""
    told = os.environ.get("RW2GTA_WORKERS")
    return int(told) if told else max(1, min(jobs, (os.cpu_count() or 2) - 1, 16, int(_memory() / 2.5)))


def _start() -> None:
    """Cyclic collection takes half the time with millions of small objects. And no worker may outlive a cancelled run."""
    gc.disable()
    parent = multiprocessing.parent_process()
    threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def _task(work, args):
    try:
        return work(*args)
    finally:
        gc.collect()


def run(work, jobs, count: int, done=lambda *_: None) -> list:
    """`work(*job)` for all jobs in other processes, results in their order. Jobs are only made when a process is free for them."""
    out, waiting, todo = [None] * count, {}, enumerate(jobs)
    n = workers(count)
    pool = cf.ProcessPoolExecutor(n, multiprocessing.get_context("spawn"), _start)
    try:
        while True:
            while len(waiting) <= n and (item := next(todo, None)) is not None:
                waiting[pool.submit(_task, work, item[1])] = item[0]
            if not waiting:
                return out
            for f in cf.wait(waiting, return_when=cf.FIRST_COMPLETED).done:
                out[waiting.pop(f)] = f.result()
                done(sum(r is not None for r in out))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
