"""Real roofs from the open laser scans of the USA (USGS 3DEP).

The scans lie on Amazon as "entwine point tiles": a cube divided into eight again and again, every node a small LAZ file.
Only the nodes over the place are fetched. Every building then gets the height of its eaves and the shape, pitch and ridge
direction that fit its points best. `Building.scan` holds the answer and `plans.make` builds it.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import gzip
import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from . import overture, roofs
try:
    import lazrs
except ImportError:                                          # an optional package: without it roofs are guessed by region
    lazrs = None
from .world import World

STORE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
EARTH = 6378137.0
FEET = 0.3048
MOST = 9_000_000                                             # points for one place
PAD = 12.0


@dataclasses.dataclass
class Scan:
    """What the laser saw of one roof. Heights are metres above the ground beside the building."""
    shape: str                                               # flat | gable | hip | shed | "" when only the heights are sure
    eave: float
    top: float
    pitch: float = 0.0
    ridge: tuple[float, float] | None = None


# ---------------------------------------------------------------- the point cloud

def scans(bbox) -> list[str]:
    """Names of the scans that cover the whole box, newest first."""
    area, out = box(*bbox), []
    for name, year, rings in json.loads(gzip.decompress((Path(__file__).parent / "assets/lidar.json.gz").read_bytes())):
        if any(min(r[::2]) <= area.bounds[2] * 100 and max(r[::2]) >= area.bounds[0] * 100 and
               min(r[1::2]) <= area.bounds[3] * 100 and max(r[1::2]) >= area.bounds[1] * 100 and
               Polygon(np.reshape(r, (-1, 2)) / 100).buffer(0.01).contains(area) for r in rings):
            out.append((year, name))
    return [n for _, n in sorted(out, reverse=True)]


def _mercator(lon, lat):
    return EARTH * math.radians(lon), EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def _points(raw: bytes, light=False) -> np.ndarray:
    """(x, y, z, class, last return) of a LAZ file, and how brightly the points shone back if `light`."""
    head, start, extra = struct.unpack_from("<HII", raw, 94)
    kind, size, count = struct.unpack_from("<BHI", raw, 104)
    if raw[25] >= 4:
        count = struct.unpack_from("<Q", raw, 247)[0] or count
    scale, at, vlr = np.array(struct.unpack_from("<6d", raw, 131)).reshape(2, 3), head, None
    for _ in range(extra):
        user, number, length = raw[at + 2:at + 18].rstrip(b"\0"), *struct.unpack_from("<HH", raw, at + 18)
        if number == 22204 and user.startswith(b"laszip"):
            vlr = raw[at + 54:at + 54 + length]
        at += 54 + length
    if not count or vlr is None:
        return np.zeros((0, 6 if light else 5))
    out = np.zeros(count * size, np.uint8)
    stream = io.BytesIO(raw)
    stream.seek(start)
    lazrs.LasZipDecompressor(stream, vlr).decompress_many(out)
    out = out.reshape(count, size)
    xyz = out[:, :12].copy().view("<i4") * scale[0] + scale[1]
    if kind & 63 >= 6:
        ret, of, cls = out[:, 14] & 15, out[:, 14] >> 4, out[:, 16]
    else:
        ret, of, cls = out[:, 14] & 7, out[:, 14] >> 3 & 7, out[:, 15] & 31
    more = (out[:, 12:14].copy().view("<u2")[:, 0],) if light else ()
    return np.column_stack((xyz, cls, ret >= of, *more))


def _nodes(pool, name: str, wanted):
    """(size of the cube, points across a node, {key: number of points}) of the nodes whose square is `wanted(x0, y0, x1, y1)`."""
    about = json.loads(overture._get(f"{STORE}/{name}/ept.json"))
    b, span = about["bounds"], about["span"]
    size = b[3] - b[0]
    get = lambda key: json.loads(overture._get(f"{STORE}/{name}/ept-hierarchy/{key}.json"))

    def inside(key):
        d, x, y, _ = map(int, key.split("-"))
        s = size / 2 ** d
        return wanted(b[0] + x * s, b[1] + y * s, b[0] + (x + 1) * s, b[1] + (y + 1) * s)

    nodes, todo = {}, ["0-0-0-0"]
    while todo:
        pages = list(pool.map(get, todo))
        todo = []
        for page in pages:
            for key, n in page.items():
                if inside(key):
                    if n == -1:
                        todo.append(key)
                    else:
                        nodes[key] = n
        todo = [k for k in todo if k not in nodes]
    return size, span, nodes


def shine(w: World, sites, patience=150.0, most=300e6) -> np.ndarray | None:
    """How brightly the ground shines back around `sites` (shapes), [row, column] in metres from the south-west corner: 0 where nothing is known,
    also below trees. Asphalt is dark, lawn bright, whatever the season and the time of day. The last of the sites are left out when it takes too long."""
    names = scans(w.bbox) if lazrs is not None and sites else []
    if not names:
        return None
    start, name = time.monotonic(), names[0]
    lo, hi = np.array(_mercator(*w.bbox[:2])), np.array(_mercator(*w.bbox[2:]))
    ext = np.array((2 * w.half_w, 2 * w.half_h))
    scale = ext / (hi - lo)
    ny, nx = int(ext[1]) + 1, int(ext[0]) + 1
    tree = shapely.STRtree(sites)
    here = lambda x0, y0, x1, y1: box(*((np.array((x0, y0)) - lo) * scale - ext / 2), *((np.array((x1, y1)) - lo) * scale - ext / 2))
    with cf.ThreadPoolExecutor(16) as pool:
        size, span, nodes = _nodes(pool, name, lambda *b: len(tree.query(here(*b), predicate="intersects")) > 0)
        deep = 0
        while size / 2 ** deep / span * scale[0] > 1.25:
            deep += 1
        keys = sorted((k for k, n in nodes.items() if n > 0 and int(k.split("-", 1)[0]) <= deep), key=lambda k: int(k.split("-", 1)[0]))
        total, count, leaves = (np.zeros(nx * ny) for _ in range(3))
        loaded = 0

        def load(key):
            if time.monotonic() - start > patience or loaded > most:
                return None
            raw = overture._get(f"{STORE}/{name}/ept-data/{key}.laz")
            p = _points(raw, True)
            at = np.floor((p[:, :2] - lo) * scale).astype(int)
            ok = ((at >= 0) & (at < (nx, ny))).all(1)
            return len(raw), at[ok, 1] * nx + at[ok, 0], p[ok, 3], p[ok, 5]
        for got in pool.map(load, keys):
            if got is None:
                continue
            much, at, cls, light = got
            loaded += much
            g = cls == 2
            total += np.bincount(at[g], light[g], nx * ny)
            count += np.bincount(at[g], minlength=nx * ny)
            leaves += np.bincount(at[(cls >= 4) & (cls <= 5)], minlength=nx * ny)

    def around(v):                                           # a metre holds about one point: look at its neighbours too
        v = np.pad(v.reshape(ny, nx), 1)
        v = v[:-2] + v[1:-1] + v[2:]
        return v[:, :-2] + v[:, 1:-1] + v[:, 2:]
    total, count, leaves = map(around, (total, count, leaves))
    return np.where((count > 1) & (leaves < 0.4 * count), total / np.maximum(count, 1), 0).astype(np.float32)      # leaves swallow a part of the light


def fetch(name: str, lo, hi, scale: float) -> np.ndarray:
    """Points of a scan between two web mercator corners, dense enough to see a roof. `scale` is metres per mercator metre."""
    with cf.ThreadPoolExecutor(16) as pool:
        size, span, nodes = _nodes(pool, name, lambda x0, y0, x1, y1: x0 < hi[0] and x1 > lo[0] and y0 < hi[1] and y1 > lo[1])
        depth = lambda k: int(k.split("-", 1)[0])
        deepest, total = 0, 0
        for d in range(max(map(depth, nodes), default=0) + 1):
            total += sum(n for k, n in nodes.items() if depth(k) == d)
            if total > MOST:
                break
            deepest = d
            if size / 2 ** d / span * scale < 0.55:
                break
        if size / 2 ** deepest / span * scale > 1.6:         # too coarse for roofs
            return np.zeros((0, 5))

        def load(key):
            p = _points(overture._get(f"{STORE}/{name}/ept-data/{key}.laz"))
            return p[(p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1]) & ~np.isin(p[:, 3], (7, 18))]
        got = list(pool.map(load, [k for k, n in nodes.items() if n > 0 and depth(k) <= deepest]))
    return np.concatenate(got) if got else np.zeros((0, 5))


def _unit(w: World, p: np.ndarray) -> float:
    """Metres per unit of height: some scans count in feet and do not say so. Mapped buildings tell, else the hills."""
    ground, tall = p[p[:, 3] == 2][::20], p[p[:, 3] != 2][::5]
    if len(ground) < 200 or not len(tall):
        return 1.0
    known = [b for b in w.buildings if b.height_known and not b.parent and b.poly.area > 60]
    if len(known) > 7:
        low, high = shapely.STRtree(shapely.points(ground[:, :2])), shapely.STRtree(shapely.points(tall[:, :2]))
        ratio = []
        for b in known[:300]:
            i, j = high.query(b.poly.buffer(-1), predicate="contains"), low.query(b.poly.buffer(12), predicate="contains")
            if len(i) > 5 and len(j) > 1:
                ratio.append(max(np.median(tall[i, 2]) - np.median(ground[j, 2]), 0.5) / b.height)
        if len(ratio) > 7:
            return FEET if np.median(ratio) > 1.85 else 1.0
    z = w.height(ground[:, 0], ground[:, 1])
    a, b = ground[:, 2] - np.median(ground[:, 2]), z - np.median(z)
    return FEET if np.std(b) > 3 and (a @ b) / (b @ b) > 1.9 else 1.0


def cloud(w: World, cache: Path) -> np.ndarray:
    """(x, y, z, class, last return) in the coordinates of the world, z in metres above some level."""
    store = cache / ("laser_" + "_".join(f"{v:.5f}" for v in w.bbox) + ".npy")
    if store.is_file():
        return np.load(store)
    out = np.zeros((0, 5), np.float32)
    lo, hi, scale = _mercator(*w.bbox[:2]), _mercator(*w.bbox[2:]), math.cos(math.radians(w.lat0))
    for name in scans(w.bbox)[:3]:
        p = fetch(name, np.array(lo) - PAD / scale, np.array(hi) + PAD / scale, scale)
        if len(p) < 0.3 * w.extent.area:                     # a hole in the scan
            continue
        lon, lat = np.degrees(p[:, 0] / EARTH), np.degrees(2 * np.arctan(np.exp(p[:, 1] / EARTH)) - math.pi / 2)
        p[:, 0], p[:, 1] = (lon - w.lon0) * w.kx, (lat - w.lat0) * 111_320.0
        p[:, 2] *= _unit(w, p)
        out = p.astype(np.float32)
        break
    np.save(store, out)
    return out


# ---------------------------------------------------------------- one roof

def _over(wings, xy) -> np.ndarray:
    """Height of a roof made of wings above its eaves."""
    best = np.full(len(xy), -np.inf)
    for w in wings:
        along = (w.a1 + w.b1 - w.a0 - w.b0) / 2 / w.length
        across = np.array((-along[1], along[0]))
        p = xy - (w.a0 + w.a1 + w.b0 + w.b1) / 4
        s, d = p @ along, np.abs(p @ across)
        z = 1 - d / w.half
        for end, sign in zip(w.ends, (-1, 1)):
            if end == "hip":
                z = np.minimum(z, (w.length / 2 - sign * s) / w.half)
        z = np.where((np.abs(s) < w.length / 2 + 0.6) & (d < w.half + 0.6), z * w.rise - w.drop, -np.inf)
        best = np.maximum(best, z)
    return best


def fit(poly: Polygon, xy: np.ndarray, h: np.ndarray) -> Scan | None:
    """The roof that fits points (height above the ground) on a footprint."""
    x0, y0, x1, y1 = poly.bounds
    cell = 1.0 if poly.area < 2500 else 2.0
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    i, j = ((xy[:, 0] - x0) / cell).astype(int).clip(0, nx - 1), ((xy[:, 1] - y0) / cell).astype(int).clip(0, ny - 1)
    order = np.lexsort((h, j * nx + i))
    key = (j * nx + i)[order]
    first = np.flatnonzero(np.diff(key, prepend=-1))
    count = np.diff(np.append(first, len(key)))
    middle = first + count // 2
    grid, px, py = np.full(nx * ny, np.nan), np.zeros(nx * ny), np.zeros(nx * ny)
    at = key[first]
    grid[at], px[at], py[at] = h[order][middle], xy[order][middle, 0], xy[order][middle, 1]
    size = poly.buffer(-0.7).area
    if len(at) < 6 or size < 8 or len(at) * cell * cell < 0.45 * size:
        return None
    z = grid[at]
    middle, low, top = float(np.median(z)), float(np.percentile(z, 8)), float(np.percentile(z, 96))
    if middle < 2.0:
        return None
    g = np.pad(grid.reshape(ny, nx), 1, constant_values=np.nan)
    dx = (g[1:-1, 2:] - g[1:-1, :-2]) / 2 / cell
    dy = (g[2:, 1:-1] - g[:-2, 1:-1]) / 2 / cell
    bend = np.abs(g[1:-1, 2:] + g[1:-1, :-2] - 2 * g[1:-1, 1:-1]) + np.abs(g[2:, 1:-1] + g[:-2, 1:-1] - 2 * g[1:-1, 1:-1])
    slope, smooth = np.hypot(dx, dy), bend < 0.3 * cell
    s = slope[np.isfinite(slope) & smooth]
    if len(s) < 5:
        return Scan("", max(low, 2.2), max(top, low + 0.3))
    level = float(np.mean(s < 0.09))
    if level > 0.55 or poly.area > 900 and level > 0.35:
        flat = z[np.abs(z - middle) < 1.2]
        return Scan("flat", float(np.median(flat)), top)
    pitch = float(np.clip(np.median(s[s > 0.12]) if (s > 0.12).sum() > 4 else np.median(s), 0.08, 1.6))
    ring = np.asarray(orient(poly.simplify(0.3), 1.0).exterior.coords)[:-1, :2]
    spots = np.column_stack((px[at], py[at]))
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    axes = [(e := c[k + 1] - c[k]) / max(np.hypot(*e), 1e-6) for k in (0, 1)]
    best, bare = None, float(np.mean(np.minimum(np.abs(z - middle), 2.0)))
    push = (0.0, 0.0)                                        # footprints lie up to two metres off
    for k in (1.0, 0.86, 1.16):
        around = [np.array((a, b)) for a in (0, -1, 1, -2, 2) for b in (0, -1, 1, -2, 2)] if k == 1.0 else [push]
        for ridge in axes:
            for shape in ("gable", "hip", "shed"):
                if shape != "shed" and (got := roofs.wings(ring, pitch * k, shape, 99.0, ridge)):
                    models = [lambda q, r=got[1]: _over(r, q)]
                elif shape == "hip":
                    continue
                elif shape == "gable":
                    models = [roofs.sheet(ring, pitch * k, 99.0, False, ridge).height]
                else:                                        # its rise is counted over the half width
                    sh = roofs.sheet(ring, pitch * k / 1.4, 99.0, True, ridge)
                    models = [dataclasses.replace(sh, across=sh.across * flip).height for flip in (1, -1)]
                for model in models:
                    for move in around:
                        roof = model(spots + move)
                        ok = np.isfinite(roof)
                        if ok.mean() < 0.7:
                            continue
                        eave = float(np.median((z - roof)[ok]))
                        miss = float(np.mean(np.minimum(np.abs(z - roof - eave)[ok], 2.0))) + (0.06 if shape == "shed" else 0.0)
                        miss += 0.02 * float(np.abs(move).sum())
                        if best is None or miss < best[0] - 1e-6:
                            best = miss, Scan(shape, max(eave, 2.0), max(top, eave + 0.3), pitch * k, (float(ridge[0]), float(ridge[1]))), move
        push = best[2] if best else push
    if best and (best[0] < min(0.75 * bare, 0.7) or pitch > 0.2 and best[0] < 0.88 * bare):
        return best[1]
    return Scan("", max(low, 2.2), max(top, low + 0.3), pitch)


def fill(w: World, cache: Path) -> int:
    """Measure the roofs of a place. Returns how many buildings were seen."""
    if lazrs is None or not scans(w.bbox) or not w.buildings:
        return 0
    try:
        p = cloud(w, cache)
    except (OSError, ValueError, KeyError, struct.error, lazrs.LazrsError) as error:       # a nice extra, never a reason to fail
        print("no laser scan:", error)
        return 0
    if not len(p):
        return 0
    ground, above = p[p[:, 3] == 2], p[~np.isin(p[:, 3], (2, 3, 4, 5, 9)) & (p[:, 4] > 0)]
    low, high = shapely.STRtree(shapely.points(ground[::3, :2])), shapely.STRtree(shapely.points(above[:, :2]))
    polys = [b.poly for b in w.buildings]
    who, what = high.query(shapely.buffer(polys, -0.5), predicate="contains")
    beside, where = low.query(shapely.buffer(polys, 7.0), predicate="contains")
    split = lambda a, b: np.split(b, np.searchsorted(a, np.arange(1, len(polys))))
    count = 0
    for b, on, by in zip(w.buildings, split(who, what), split(beside, where)):
        if b.parent or b.min_height > 0 or len(on) < 8 or len(by) < 4:
            continue
        q = above[on]
        if (q[:, 3] == 6).mean() > 0.4:
            q = q[q[:, 3] == 6]
        h = q[:, 2] - float(np.percentile(ground[::3][by, 2], 35))
        keep = h > 1.8
        if keep.mean() < 0.5:                                # built after the scan, or gone before
            continue
        found = fit(b.poly, q[keep, :2].astype(float), h[keep].astype(float))
        if found is None or found.top > 480:
            continue
        b.scan, b.height, b.height_known = found, found.top, True
        storey = {"house": 2.8, "apartments": 3.0, "commercial": 4.0, "office": 3.8, "industrial": 5.5, "civic": 4.2}.get(b.kind, 3.3)
        b.floors = max(1, round(found.eave / storey))
        count += 1
    return count
