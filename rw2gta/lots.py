"""Car parks nobody mapped, seen in the aerial photo that also gives the roof colours.

Blocks of flats, schools and shops have their parking bays along the service roads between the houses. The map data often knows only the
road. In the photo such a road is much wider than a lane: asphalt, cars and shade up to the end of the bays. Both sides of every service
road are looked at metre by metre. Trees hide a part, so there are three answers here too: a gap below a tree is bridged when there are
bays on both sides of it, and lawn ends the row. Where nothing is seen nothing is made up.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

from .pavements import _sample

NEAR, FAR = 3.6, 8.4                                         # where the bays of one side begin and end, metres from the middle of the road
STEPS = np.arange(NEAR + 0.2, FAR - 0.4, 0.5)
SHADE, NIGHT = 72.0, 40.0                                    # darker is shade, where asphalt looks blue and lawn green; and too dark to tell
GREY = 6.0                                                   # how much greener than grey asphalt may be
SPREAD = 26.0                                                # and how colourful
SHORT, BRIDGE = 8.0, 22.0                                    # shortest row, longest gap that trees may hide
LARGE = 230.0                                                # m2: a building with a car park, not a house with a garage


def judge(green, light, spread) -> np.ndarray:
    """1 asphalt or cars, 2 the same in the shade, -1 surely not, 0 hidden, for every metre of a side from [metre, step of STEPS]."""
    lit = (light > SHADE) & (green < GREY) & (spread < SPREAD)
    hard = lit | (light > NIGHT) & (light <= SHADE) & (green < -1) & (spread < SPREAD)
    lawn = (light > SHADE + 25) & (green >= GREY)
    share, not_ = hard.mean(1), lawn.mean(1)
    return np.where((share > 0.6) & (not_ < 0.15), np.where(lit.mean(1) > 0.35, 1, 2), np.where(not_ > 0.4, -1, 0))


def judge_laser(shine, limit) -> np.ndarray:
    """The same from the laser scan. Concrete is as bright as lawn there and counts as lawn."""
    known = (shine > 0).mean(1)
    dark, bright = ((shine > 0) & (shine < limit)).mean(1), (shine >= limit).mean(1)
    return np.where((known > 0.4) & (dark > 0.75 * known), 1, np.where((known > 0.4) & (bright > 0.5 * known), -1, 0))


def rows(seen) -> list[tuple[int, int]]:
    """Runs of metres with bays: [(from, to)]."""
    out, start, last, count, sunny = [], None, None, 0, 0
    for i, v in enumerate([*seen, -1]):
        if v > 0:
            if start is None:
                start, count, sunny = i, 0, 0
            last, count, sunny = i, count + 1, sunny + (v == 1)
        elif start is not None and (v == -1 or i - last > BRIDGE):
            if last + 1 - start >= SHORT and count >= 0.35 * (last + 1 - start) and (sunny >= 4 or count >= 20):
                out.append((start, last + 1))
            start = None
    return out


def _wanted(w):
    """Service roads beside buildings that need more than a garage."""
    large = shapely.STRtree([b.poly for b in w.buildings if b.poly.area > LARGE and not b.parent] or [shapely.Point()])
    small = shapely.STRtree([b.poly for b in w.buildings if 60 < b.poly.area <= LARGE and not b.parent] or [shapely.Point()])
    for r in w.roads:
        if r.cls != "service" or r.bridge or r.tunnel or len(r.line) < 2 or r.subclass not in ("", "parking_aisle", None):
            continue
        line = LineString(r.line)
        near = len(large.query(line, predicate="dwithin", distance=30.0))
        if near and near >= 0.5 * len(small.query(line, predicate="dwithin", distance=22.0)):
            yield r, line


def _unseen(w, img, line) -> bool:
    """Whether the photo has nothing to say about a road."""
    if img is None:
        return True
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, 9)))
    return (_colours(w, img, p[:, 0], p[:, 1]).max(-1) < 4).mean() > 0.3


def _laser(w, img, cache):
    """(brightness of the ground, limit below which it is asphalt) around the roads the photo does not show, or None."""
    from . import lidar
    blind = sorted((line for _, line in _wanted(w) if _unseen(w, img, line)), key=lambda q: q.distance(shapely.Point(0, 0)))
    if not blind or cache is None:
        return None
    store = cache / ("shine_" + "_".join(f"{v:.5f}" for v in w.bbox) + f"_{len(blind)}.npz")
    if store.is_file():
        got = np.load(store)["shine"]
    else:
        try:
            got = lidar.shine(w, [q.buffer(FAR + 3) for q in blind])
        except (OSError, ValueError, KeyError) as error:     # a nice extra, never a reason to fail
            print("no laser scan of the ground:", error)
            return None
        if got is None:
            return None
        np.savez_compressed(store, shine=got)
    limit = _limit(w, got)
    return None if limit is None else (got, limit)


def _limit(w, shine) -> float | None:
    """Halfway between the streets and the yards of this place, None where the two look alike."""
    ways = [LineString(r.line).buffer(max(1.0, r.width / 2 - 1)) for r in w.roads if r.drivable and not r.tunnel and not r.bridge and len(r.line) > 1]
    if not ways:
        return None
    j, i = np.nonzero(shine)
    if len(j) > 400_000:
        k = np.random.default_rng(1).choice(len(j), 400_000, replace=False)
        j, i = j[k], i[k]
    pts, v = shapely.points(i + 0.5 - w.half_w, j + 0.5 - w.half_h), shine[j, i]
    near = lambda shapes, far: np.isin(np.arange(len(pts)), shapely.STRtree(shapes).query(pts, predicate="dwithin", distance=far)[0])
    on, homes = near(ways, 0.01), [b.poly for b in w.buildings]
    yard = ~near(ways, 4.0) & (near(homes, 9.0) if homes else True) & ~(near(homes, 1.0) if homes else False)
    if on.sum() < 200 or yard.sum() < 200:
        return None
    road, lawn = np.median(v[on]), np.percentile(v[yard], 75)
    return float((road + lawn) / 2) if road < 0.8 * lawn else None


def look(w, img, laser=None):
    """[(road, from, to, side)]: rows of bays, stations along the road, side 1 left and -1 right."""
    out = []
    ways = [r for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    tree = shapely.STRtree([LineString(r.line) for r in ways])
    for r, line in _wanted(w):
        s = np.arange(0.5, line.length)
        if len(s) < SHORT:
            continue
        p, q = (shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(s + d, 0, line.length))) for d in (-0.4, 0.4))
        t = (q - p) / np.maximum(np.hypot(*(q - p).T), 1e-9)[:, None]
        p = (p + q) / 2
        for side in (1, -1):
            x, y = (p[:, k, None] + n[:, None] * side * STEPS for k, n in ((0, -t[:, 1]), (1, t[:, 0])))
            inside = (np.abs(x) < w.half_w - 1).all(1) & (np.abs(y) < w.half_h - 1).all(1)
            mid = shapely.points(x[:, len(STEPS) // 2], y[:, len(STEPS) // 2])
            over = np.zeros(len(s), bool)                    # the asphalt there belongs to another road
            for i in tree.query(line, predicate="dwithin", distance=FAR + 6):
                if ways[i] is not r and (ways[i].cls != r.cls or tree.geometries[i].intersects(line)):
                    over |= shapely.dwithin(tree.geometries[i], mid, ways[i].width / 2 + 1.5)
            inside &= ~over
            if not _unseen(w, img, line):
                green, light = _sample(w, img, x, y)
                rgb = _colours(w, img, x, y)
                seen = judge(green, light, rgb.max(-1) - rgb.min(-1))
            elif laser is not None:
                seen = judge_laser(laser[0][np.clip((y + w.half_h).astype(int), 0, laser[0].shape[0] - 1), np.clip((x + w.half_w).astype(int), 0, laser[0].shape[1] - 1)], laser[1])
            else:
                break
            seen = np.where(inside, seen, -1)
            out += [(r, float(a), float(b), side) for a, b in rows(seen)]
    return out


def lawns(w, img, cell=4.0) -> list:
    """Green squares in business areas, where unmapped ground otherwise counts as car park."""
    from .ground import BUSINESS
    zones = shapely.union_all([a.poly for a in w.areas if a.cls in BUSINESS])
    if zones.is_empty:
        return []
    zones = zones.buffer(8)
    shapely.prepare(zones)
    nx, ny = int(2 * w.half_w / cell), int(2 * w.half_h / cell)
    x, y = np.meshgrid((np.arange(nx) + 0.5) * cell - w.half_w, (np.arange(ny) + 0.5) * cell - w.half_h)
    x, y = x.ravel(), y.ravel()
    here = shapely.contains_xy(zones, x, y)
    x, y = x[here], y[here]
    if not len(x):
        return []
    off = np.array([(a, b) for a in (-1.4, 0, 1.4) for b in (-1.4, 0, 1.4)])
    green, light = _sample(w, img, x[:, None] + off[:, 0], y[:, None] + off[:, 1])
    own = ((green >= GREY) & (light > NIGHT)).mean(1) > 0.6
    h = cell / 2 + 0.05
    whole = shapely.union_all(shapely.box(x[own] - h, y[own] - h, x[own] + h, y[own] + h)).buffer(3).buffer(-6).buffer(3)      # no single trees
    return [p.simplify(1.0) for p in shapely.get_parts(whole) if p.geom_type == "Polygon" and p.area > 150]


def _colours(w, img, x, y):
    high, wide = img.shape[:2]
    i = np.clip(((x + w.half_w) / (2 * w.half_w) * wide).astype(int), 0, wide - 1)
    j = np.clip(((w.half_h - y) / (2 * w.half_h) * high).astype(int), 0, high - 1)
    return img[j, i].astype(np.float32)


def fill(w, img, cache=None) -> int:
    """Add the car parks to `w.areas`. Their roads get the tag `bays`. Returns how many rows there are."""
    from .roads import strip
    from .world import Area
    w.lawns = [] if img is None else lawns(w, img)
    known = [a.poly for a in w.areas if a.cls == "parking"]
    taken = np.array(known + [b.poly.buffer(1.0, join_style="mitre") for b in w.buildings] +
                              [LineString(r.line).buffer(r.width / 2 + 3) for r in w.roads if r.drivable and r.cls != "service" and len(r.line) > 1], object)
    tree, count = shapely.STRtree(taken), 0
    laser, own, ways = _laser(w, img, cache), [], {}
    for r, a, b, side in look(w, img, laser):
        row = strip(r.line, a, b, side * (FAR + 0.1) / 2, FAR + 0.1)
        if not row.is_valid:
            continue
        free = row.difference(shapely.union_all(taken[tree.query(row, predicate="intersects")]))
        if free.area < 0.5 * row.area:
            continue
        own += [p for p in shapely.get_parts(free) if p.geom_type == "Polygon" and p.area > SHORT * FAR * 0.8]
        r.tags["bays"] = "seen"
        ways[id(r)] = r
        count += 1
    # what lies between the rows of a wide car park, and beside its road
    lanes = np.array([LineString(r.line).buffer(r.width / 2, cap_style="flat") for r in w.roads if r.cls == "service" and len(r.line) > 1], object)
    drive = shapely.STRtree(lanes)
    for r in ways.values():
        for p in _asphalt(w, img, laser, LineString(r.line)):
            free = p.difference(shapely.union_all([*taken[tree.query(p, predicate="intersects")], *lanes[drive.query(p, predicate="intersects")]]))
            free = free.buffer(-1.2, join_style="mitre").buffer(1.2, join_style="mitre")          # not the rim of the road itself
            own += [q for q in shapely.get_parts(free) if q.geom_type == "Polygon" and q.area > 60]
    if own:
        for p in shapely.get_parts(shapely.union_all(own).buffer(0.6, join_style="mitre").buffer(-0.6, join_style="mitre")):
            if p.geom_type == "Polygon":
                w.areas.append(Area(p.simplify(0.5), "parking"))
    return count


def _asphalt(w, img, laser, line, reach=20.0) -> list:
    """Open asphalt within `reach` of a road, as smooth shapes."""
    zone = line.buffer(reach, quad_segs=2)
    x0, y0, x1, y1 = zone.intersection(w.extent.buffer(-1)).bounds or (0, 0, 0, 0)
    x, y = np.meshgrid(np.arange(np.floor(x0), x1) + 0.5, np.arange(np.floor(y0), y1) + 0.5)
    if not x.size:
        return []
    if not _unseen(w, img, line):
        green, light = _sample(w, img, x, y)
        rgb = _colours(w, img, x, y)
        spread = rgb.max(-1) - rgb.min(-1)
        dark = (light > SHADE) & (green < GREY) & (spread < SPREAD) | (light > NIGHT) & (light <= SHADE) & (green < -1) & (spread < SPREAD)
    elif laser is not None:
        v = laser[0][np.clip((y + w.half_h).astype(int), 0, laser[0].shape[0] - 1), np.clip((x + w.half_w).astype(int), 0, laser[0].shape[1] - 1)]
        dark = (v > 0) & (v < laser[1])
    else:
        return []
    dark &= shapely.contains_xy(zone, x, y)
    if not dark.any():
        return []
    step = np.diff(np.pad(dark, ((0, 0), (1, 1))).astype(np.int8), axis=1)       # one box for every run of dark metres
    (j, i), k = np.nonzero(step == 1), np.nonzero(step == -1)[1]
    a, b = x[0, 0] - 0.5, y[j, 0]
    whole = shapely.union_all(shapely.box(a + i - 0.01, b - 0.51, a + k + 0.01, b + 0.51)).simplify(0.6).buffer(1.6, quad_segs=2).buffer(-4.1, quad_segs=2).buffer(2.5, quad_segs=2)
    return [p.simplify(0.7) for p in shapely.get_parts(whole) if p.geom_type == "Polygon" and p.area > 100]
