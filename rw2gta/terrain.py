"""Terrain grading: road profiles, bridge heights, building pads, sea and lake beds.

Works on a fine grid over the whole map. `grade` fills `w.land` (dry ground, continued
under water), `w.bed` (bottom of water bodies), `w.water_z` (surface of inland water) and
`w.dem`, the composite that `World.height` samples, plus `Road.z` for every road.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from . import boats, rail
from .roads import stations
from .world import STREETS, World, _polys, split_road

STEP = 2.5                   # grid spacing
VERGE = 5.4                  # least level strip beside a road: a sidewalk and one grid cell
BLEND = 8.0                  # distance over which a road embankment fades into the terrain
SMOOTH = 22.0                # smoothing length of road profiles
CLEARANCE = 5.6              # deck height above a road below; decks are ~0.8 thick
CULVERT = 14.0               # narrower water is piped under roads instead of bridged
SOFT_SHORE = {"beach", "sand", "wetland", "shingle", "reef"}
MAX_SLOPE = {"motorway": 0.07, "trunk": 0.09, "primary": 0.12, "secondary": 0.14, "tertiary": 0.17, "rail": 0.035}


def grade(w: World) -> None:
    if w.land is not None:
        return
    _refine(w)
    _cross_water(w)
    x, y = w.grid_points()
    pts = shapely.points(x.ravel(), y.ravel())
    inner = np.clip(x, 0.1 - w.half_w, w.half_w - 0.1), np.clip(y, 0.1 - w.half_h, w.half_h - 0.1)  # off the border
    coast = lambda g: [g.boundary.difference(w.extent.boundary.buffer(0.2))]
    wet = shapely.contains_xy(w.water, *inner) if not w.water.is_empty else np.zeros(x.shape, bool)
    shore = _distance(pts, coast(w.water) if not w.water.is_empty else [], 50.0)[1].reshape(x.shape)
    lakes = shapely.union_all([p for p, _ in w.lakes]) if w.lakes else Polygon()
    in_lake = shapely.contains_xy(lakes, *inner) if w.lakes else np.zeros(x.shape, bool)
    lake_shore = _distance(pts, coast(lakes) if w.lakes else [], 50.0)[1].reshape(x.shape)

    if w.city:
        w.dem = w.dem * (1 - w.city[1]) + w.city[0] * w.city[1]

    # dry ground never dips below the sea or a lake next to it
    beach = _distance(pts, [a.poly for a in w.areas if a.cls in SOFT_SHORE], 0.01)[1].reshape(x.shape) < 1
    sea_floor = np.where(beach, np.minimum(1.5, 0.1 + shore * 0.08), np.minimum(2.2, 1.2 + shore * 0.1))
    sea_floor[wet] = np.where(beach, 0.1, 1.2)[wet]
    land = np.where(np.minimum(lake_shore, shore) < shore, w.dem, np.maximum(w.dem, sea_floor))
    w.water_z = np.full(x.shape, np.nan)
    if w.lakes:
        which, far = _distance(pts, [p for p, _ in w.lakes], 8.0)
        near = np.isfinite(far)
        flat = np.array([np.nan if z is None else z for _, z in w.lakes])
        level = np.where(np.isnan(flat[which]), w.dem.ravel() - 0.5, flat[which])
        w.water_z.ravel()[near] = level[near]
        land = np.where(near.reshape(x.shape), np.maximum(land, w.water_z + 0.15), land)
        bank = w.water_z + 0.15 + 0.3 * np.maximum(far.reshape(x.shape) - w.dem_step, 0.0)      # lawns run down to the pond, no walls
        built = w.city[1] > 0.5 if w.city else np.zeros(x.shape, bool)
        land = np.where(near.reshape(x.shape) & ~built, np.minimum(land, bank), land)
    piers = [a.poly.buffer(3) for a in w.areas if a.cls == "pier"]
    if wet.any() and w.buildings:
        near = shapely.dwithin(np.array([b.poly for b in w.buildings], object), w.water, 9.0)
        piers += [b.poly.buffer(4) for b, n in zip(w.buildings, near) if n]
    if piers and wet.any():
        on = np.isfinite(_distance(pts, piers, 0.01)[1]).reshape(x.shape) & (shore < 1e9) & (wet | (shore < 4)) & ~in_lake
        land = np.where(on, np.maximum(land, 2.0), land)

    w.land = w.dem = land
    _profiles(w)
    _pads(w, pts, _corridors(w, x, y))
    if wet.any():                                            # waves must not wash over the banks
        w.land = np.where((shore < 6) & ~beach & ~np.isfinite(lake_shore) & (w.city[1] > 0.5 if w.city else True), np.maximum(w.land, 1.5), w.land)
    _lengthen(w)
    _footbridges(w)
    sea_bed = -np.minimum(0.7 + np.where(np.isfinite(shore), shore, 50.0) * 0.25, 12.0)
    lake_bed = w.water_z - 0.3 - np.minimum(np.where(np.isfinite(lake_shore), lake_shore, 50.0) * 0.12, 0.7)   # one can wade, not swim
    if w.pools:
        lake_bed = np.where(np.isfinite(_distance(pts, w.pools, 3.0)[1]).reshape(x.shape), w.water_z - 1.0, lake_bed)
    w.bed = np.where(np.isfinite(lake_bed) & (in_lake | ~wet), lake_bed, sea_bed)
    w.dem = np.where(wet, w.bed, w.land)
    for r in w.roads:
        if r.z is None:
            r.z = w.height(r.line[:, 0], r.line[:, 1])


def _refine(w: World) -> None:
    if w.dem_step <= STEP:
        return
    nx, ny = int(np.ceil(2 * w.half_w / STEP)) + 1, int(np.ceil(2 * w.half_h / STEP)) + 1
    x, y = np.meshgrid(np.arange(nx) * STEP - w.half_w, np.arange(ny) * STEP - w.half_h)
    if w.city:
        w.city = tuple(w.sample(g, x, y) for g in w.city)
    w.dem, w.dem_step = w.height(x, y), STEP


def _distance(pts, geoms, reach):
    """Nearest geometry per point: (index, distance), distance inf beyond reach."""
    idx, dist = np.zeros(len(pts), int), np.full(len(pts), np.inf)
    parts, owner, large = [], [], []
    for i, g in enumerate(geoms):
        for p in shapely.get_parts(g):
            if p.geom_type == "Point" or p.geom_type == "Polygon" and shapely.get_num_coordinates(p) < 60:
                parts.append(p)
            else:  # short pieces keep the tree selective
                if p.geom_type == "Polygon":
                    large.append((i, p))
                for ring in shapely.get_parts(p.boundary) if p.geom_type == "Polygon" else [p]:
                    c = shapely.get_coordinates(ring)
                    parts += [LineString(c[k:k + 9]) for k in range(0, len(c) - 1, 8)]
            owner += [i] * (len(parts) - len(owner))
    if parts:
        (p, g), d = shapely.STRtree(parts).query_nearest(pts, max_distance=reach, return_distance=True, all_matches=False)
        idx[p], dist[p] = np.array(owner)[g], d
    if large:                                                # and whoever stands inside of them
        p, g = shapely.STRtree([q for _, q in large]).query(pts)
        x, y, order = shapely.get_x(pts[p]), shapely.get_y(pts[p]), np.argsort(g, kind="stable")
        for k, some in enumerate(np.split(order, np.searchsorted(g[order], np.arange(1, len(large))))):
            shapely.prepare(large[k][1])
            some = p[some[shapely.contains_xy(large[k][1], x[some], y[some])]]
            idx[some], dist[some] = large[k][0], 0.0
    return idx, dist


def _cross_water(w: World) -> None:
    """Pipe narrow water under roads, carry roads over wide water, keep piers and houses dry."""
    if w.water.is_empty:
        return
    shapely.prepare(w.water)
    roads, dry = [], [a.poly for a in w.areas if a.cls == "pier"]
    w.boats = [b for b in w.buildings if not b.parent and boats.afloat(w, b, dry)]
    ids = {id(b) for b in w.boats}
    w.buildings = [b for b in w.buildings if id(b) not in ids]
    for r in w.roads:
        line = LineString(r.line)
        if r.bridge or r.tunnel or not w.water.intersects(line):
            roads.append(r)
            continue
        wet = [p for p in shapely.get_parts(line.intersection(w.water)) if p.length > 0.5]
        cuts = []
        for p in wet:
            on_pier = any(d.contains(p.centroid) for d in dry[:200] if d.distance(p.centroid) < 1)
            if p.length < CULVERT:
                dry.append(p.buffer(r.width / 2 + (3.5 if r.cls in STREETS else 1.0)))
            elif not on_pier:
                a, b = (line.project(shapely.Point(p.coords[k])) / line.length for k in (0, -1))
                cuts += [f for f in (a, b) if 2 < f * line.length < line.length - 2]
        parts = split_road(r, sorted(cuts))
        for q in parts:
            mid = LineString(q.line).interpolate(0.5, normalized=True)
            if any(p.length >= CULVERT for p in wet) and w.water.contains(mid) and not any(d.contains(mid) for d in dry):
                q.bridge, q.level = True, max(1, q.level)
        roads += parts
    w.roads = roads
    dry += [b.poly.buffer(1.5, join_style="mitre") for b in w.buildings if w.water.intersects(b.poly)]
    if dry:
        w.water = shapely.make_valid(w.water.difference(unary_union(dry)))
        w.lakes = [(q, z) for p, z in w.lakes for q in _polys(p.intersection(w.water)) if q.area > 1]


# ---------------------------------------------------------------- road profiles

def _densify(line, step=6.0):
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def _profiles(w: World) -> None:
    """Heights along all streets and bridges, solved together so that junctions agree."""
    roads = [r for r in w.roads if (r.drivable or r.bridge) and not r.tunnel and len(r.line) > 1] + rail.heavy(w)
    if not roads:
        return
    for r in roads:
        r.line = _densify(r.line)
    xy = np.concatenate([r.line for r in roads])
    count = np.array([len(r.line) for r in roads])
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    _, first, node = np.unique(np.round(xy / 0.05).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    node = node.ravel()
    n = len(first)
    last = np.zeros(len(xy), bool)
    last[start + count - 1] = True
    i, j = node[:-1][~last[:-1]], node[1:][~last[:-1]]
    ln = np.hypot(*(xy[1:] - xy[:-1])[~last[:-1]].T)
    keep, ln = i != j, np.maximum(ln, 0.1)
    of = np.repeat(np.arange(len(roads)), count)[:-1][~last[:-1]][keep]
    i, j, ln = i[keep], j[keep], ln[keep]
    bridge = np.array([r.bridge for r in roads])[of]
    limit = np.array([MAX_SLOPE.get(r.cls, 0.2) for r in roads])[of]
    limit[bridge] = np.minimum(limit[bridge], 0.14)

    target = w.sample(w.land, *xy[first].T)
    total = lambda v: np.bincount(i, v, n) + np.bincount(j, v, n)
    mass = total(np.where(bridge, 0.0, ln / 2)) + 1e-6
    ends = node[np.concatenate([(start, start + count - 1)[k][[r.bridge for r in roads]] for k in (0, 1)])]
    mass[ends] += 1e-3                                       # a deck hanging free at the map edge
    stiff = SMOOTH ** 2 / ln
    z = _solve(lambda v: mass * v + total_diff(v, stiff, i, j, n), mass * target, mass + total(stiff), target)
    for level in sorted({r.level for r in roads if r.bridge and r.level >= 0}):   # upper decks clear the lower ones
        z = z + _spread(_lift(w, roads, start, node, z, level), i, j, ln)
        for r, s, c in zip(roads, start, count):
            if r.bridge and r.level == level:                 # straight spans between the high points, not waves
                ids = node[s:s + c]
                z[ids] = np.maximum(z[ids], _hull(stations(r.line), z[ids]))
    inv = 1 / np.maximum(total(np.ones(len(i))), 1)
    for _ in range(300):                                      # pull edges that are too steep together
        dz = z[j] - z[i]
        over = np.sign(dz) * np.maximum(np.abs(dz) - limit * ln, 0)
        if np.abs(over).max() < 0.02:
            break
        z += 0.8 * inv * (np.bincount(i, over, n) - np.bincount(j, over, n))
    for r, s, c in zip(roads, start, count):
        r.z = z[node[s:s + c]]


def _lengthen(w: World, least=0.45, reach=36.0) -> None:
    """Carry a road bridge on over its approach until the ground is level with it on both sides. Where a lower road or
    bank passes close by there is no room for an embankment, and the pavement would slide down to it."""
    ends: dict[str, list] = {}
    for r in w.roads:
        if r.cls in STREETS and not r.tunnel and r.z is not None and len(r.line) > 1:
            for c, f in r.connectors:
                ends.setdefault(c, []).append((r, f))
    for pair in ends.values():
        if len(pair) != 2 or sum(r.bridge for r, _ in pair) != 1 or any(1e-6 < f < 1 - 1e-6 for _, f in pair):
            continue
        (deck, fd), (way, fw) = sorted(pair, key=lambda p: not p[0].bridge)
        line, z = (way.line, way.z) if fw < 0.5 else (way.line[::-1], way.z[::-1])            # away from the bridge
        s = stations(line)
        far = max((o.width / 2 + 2.5 for c, f in way.connectors if abs(f - fw) > 0.5 for o in w.roads
                   if o is not way and o.cls in STREETS and any(k == c for k, _ in o.connectors)), default=2.0)
        most = min(reach, s[-1] - far)
        near = min([abs(f - fw) * s[-1] for _, f in way.connectors if abs(f - fw) > 1e-6] or [s[-1]])
        most = min(most, near - 1.0 if near < s[-1] - 0.5 else most)
        edge, at = max(deck.width, way.width) / 2 + 2.3, 0.0
        point = lambda d: np.array([np.interp(d, s, line[:, i]) for i in (0, 1)])
        for d in np.arange(0.5, max(most, 0.5) + 0.01, 1.5):
            p, q = point(max(d - 0.5, 0)), point(d + 0.5)
            u = (q - p) / max(np.hypot(*(q - p)), 1e-6)
            sides = np.array([(p + q) / 2 + k * edge * np.array((-u[1], u[0])) for k in (1, 0.8, -0.8, -1)])
            if np.interp(d, s, z) - w.sample(w.land, *sides.T).min() > least:
                at = min(d + 1.5, most)
        if at < 2 or s[-1] - at < 2:
            continue
        k = (s > 0.05) & (s < at - 0.05)
        more, mz = np.vstack((line[k], point(at))), np.append(z[k], np.interp(at, s, z))
        old = stations(deck.line)[-1]
        if fd < 0.5:
            deck.line, deck.z = np.vstack((more[::-1], deck.line)), np.concatenate((mz[::-1], deck.z))
        else:
            deck.line, deck.z = np.vstack((deck.line, more)), np.concatenate((deck.z, mz))
        new = stations(deck.line)[-1]
        deck.connectors = [(c, f if f in (0.0, 1.0) and abs(f - fd) < 1e-6 else (f * old + (new - old if fd < 0.5 else 0)) / new) for c, f in deck.connectors]
        k = s > at + 0.05
        rest, rz = np.vstack((point(at), line[k])), np.concatenate(([np.interp(at, s, z)], z[k]))
        away = lambda f: max(0.0, (abs(f - fw) * s[-1] - at) / (s[-1] - at))
        way.connectors = [(c, away(f) if fw < 0.5 else 1 - away(f)) for c, f in way.connectors]
        way.line, way.z = (rest, rz) if fw < 0.5 else (rest[::-1], rz[::-1])


def _footbridges(w: World) -> None:
    """Bring the ends of footbridges to the finished ground, which roads and buildings have changed since."""
    foot = [r for r in w.roads if r.bridge and not r.tunnel and not r.drivable and r.z is not None and len(r.line) > 1]
    if not foot:
        return
    key = lambda p: (round(float(p[0]) * 20), round(float(p[1]) * 20))
    fixed = {key(p) for r in w.roads if r.bridge and r.drivable for p in r.line}
    ids: dict = {}
    where = [np.array([ids.setdefault(key(p), len(ids)) for p in r.line]) for r in foot]
    n = len(ids)
    ends = np.bincount(np.concatenate([k[[0, -1]] for k in where]), minlength=n)
    known, shift = np.zeros(n, bool), np.zeros(n)
    known[[i for k, i in ids.items() if k in fixed]] = True
    lines = np.zeros((n, n))
    for r, k in zip(foot, where):
        away = np.maximum(np.hypot(*np.diff(r.line, axis=0).T), 0.1)
        np.add.at(lines, (k[:-1], k[1:]), 1 / away)
        for e, p, q in ((k[0], r.line[0], r.line[1]), (k[-1], r.line[-1], r.line[-2])):
            out = p + (p - q) / max(np.hypot(*(p - q)), 1e-6) * 1.5
            if ends[e] == 1 and not known[e] and not shapely.contains_xy(w.water, *out):
                known[e], shift[e] = True, float(w.sample(w.land, *out)) - r.z[0 if e == k[0] else -1]
    lines = lines + lines.T
    system = np.diag(lines.sum(1) + 1e-9) - lines
    free = ~known
    rise = np.where(shift > 0, shift, 0.0)                   # a deck that is too low is lifted as a whole
    if free.any() and known.any():
        rise[free] = np.linalg.solve(system[np.ix_(free, free)], -system[np.ix_(free, known)] @ rise[known])
    for r, k in zip(foot, where):
        r.z = r.z + rise[k]
        at = stations(r.line)
        for e, far in ((k[0], at), (k[-1], at[-1] - at)):     # one that is too high gets steps down at its end
            if shift[e] < 0:
                r.z = np.minimum(r.z, r.z[0 if far is at else -1] + shift[e] + 0.6 * far)


def total_diff(v, k, i, j, n):
    f = k * (v[i] - v[j])
    return np.bincount(i, f, n) - np.bincount(j, f, n)


def _solve(apply, b, diag, x, steps=800):
    """Preconditioned conjugate gradients."""
    r = b - apply(x)
    p = s = r / diag
    rs = r @ s
    for _ in range(steps):
        if rs < 1e-9 * len(b):
            break
        q = apply(p)
        a = rs / (p @ q)
        x, r = x + a * p, r - a * q
        s = r / diag
        rs, old = r @ s, rs
        p = s + rs / old * p
    return x


def _lift(w, roads, start, node, z, level):
    """Extra height the bridges of one level need above the roads and water they cross, at the crossing only."""
    lift = np.zeros(len(z))
    low = [k for k, r in enumerate(roads) if (r.drivable or r.cls == "rail") and (not r.bridge or r.level < level)]
    lines = [LineString(r.line) for r in roads]
    tree = shapely.STRtree([lines[k] for k in low])
    joints = lambda r: {c for c, _ in r.connectors}
    ids = lambda k: node[start[k]:start[k] + len(roads[k].line)]
    for k, r in enumerate(roads):
        if not r.bridge or r.level != level:
            continue
        at, need = stations(r.line), np.zeros(len(r.line))
        for q in tree.query(lines[k], predicate="intersects"):
            other = roads[low[q]]
            for p in shapely.get_parts(lines[k].intersection(lines[low[q]])):
                here, there = lines[k].project(p.centroid), lines[low[q]].project(p.centroid)
                if min(here, lines[k].length - here) < 3 or other.level >= r.level:
                    continue
                if joints(r) & joints(other):                  # they meet on the deck
                    continue
                gap = np.interp(here, at, z[ids(k)]) - np.interp(there, stations(other.line), z[ids(low[q])])
                over = np.abs(at - here) < max(other.width / 2 + 2, 6)
                need[over] = np.maximum(need[over], CLEARANCE - gap)
        pts = shapely.points(r.line)
        wet = shapely.contains(w.water, pts)
        if wet.any():
            surface = w.sample(w.water_z, *r.line.T)
            clear = 1.6 + np.minimum(2.4, 0.045 * shapely.distance(w.water.boundary, pts)) + np.nan_to_num(surface)
            need = np.where(wet, np.maximum(need, clear - z[ids(k)]), need)
        np.maximum.at(lift, ids(k), np.minimum(need, 14.0))
    return lift


def _hull(s, z):
    """Upper concave envelope of a profile."""
    top = []
    for k in range(len(s)):
        while len(top) > 1 and (z[top[-1]] - z[top[-2]]) * (s[k] - s[top[-2]]) <= (z[k] - z[top[-2]]) * (s[top[-1]] - s[top[-2]]):
            top.pop()
        top.append(k)
    return np.interp(s, s[top], z[top])


def _spread(lift, i, j, ln, slope=0.05):
    """Carry a lift into the approach roads as ramps."""
    for _ in range(80):
        before = lift.copy()
        np.maximum.at(lift, i, before[j] - slope * ln)
        np.maximum.at(lift, j, before[i] - slope * ln)
        if np.abs(lift - before).max() < 0.01:
            break
    return np.maximum(lift, 0)


# ---------------------------------------------------------------- grid

def _corridors(w: World, x, y):
    """Cut and fill the grid to the road profiles. Returns the distance to the nearest road's level strip."""
    roads = [r for r in [*w.roads, *rail.heavy(w)] if r.z is not None and not r.bridge]
    if not roads:
        return np.full(x.shape, np.inf)
    a, b = (np.concatenate([np.column_stack((r.line, r.z))[s] for r in roads]) for s in (slice(None, -1), slice(1, None)))
    half = np.repeat([r.width / 2 for r in roads], [len(r.line) - 1 for r in roads])
    walks = [LineString(r.line) for r in w.roads if r.subclass == "sidewalk"]
    away = _distance(shapely.points((a + b)[:, :2] / 2), walks, 18.0)[1] - half + 4.6                  # past the far edge of a mapped sidewalk
    verge = np.where(away < 12, np.maximum(away, VERGE), VERGE)
    landing = [c for r in w.roads if r.bridge and r.drivable for c in (r.line[0], r.line[-1])]
    if landing:                                              # room for the pavements that come off a bridge
        at = np.isfinite(_distance(shapely.points((a + b)[:, :2] / 2), [shapely.Point(c) for c in landing], 16.0)[1])
        verge = np.where(at, np.maximum(verge, 7.5), verge)
    top, bottom, near = np.zeros(x.size), np.zeros(x.size), np.full(x.size, np.inf)
    ny, nx = x.shape
    reach = half + verge + BLEND
    # rasterise each segment's neighbourhood; chunks of equal window size are vectorised
    lo = np.minimum(a[:, :2], b[:, :2]) - reach[:, None]
    i0 = np.floor((lo + (w.half_w, w.half_h)) / w.dem_step).astype(int)
    size = int(np.ceil((2 * reach.max() + 6) / w.dem_step)) + 2
    oy, ox = (g.ravel() for g in np.mgrid[0:size, 0:size])
    for k in range(0, len(a), 2000):
        s = slice(k, k + 2000)
        col, row = i0[s, :1] + ox, i0[s, 1:] + oy
        px, py = col * w.dem_step - w.half_w, row * w.dem_step - w.half_h
        d = b[s] - a[s]
        t = ((px - a[s, :1]) * d[:, :1] + (py - a[s, 1:2]) * d[:, 1:2]) / np.maximum((d[:, :2] ** 2).sum(1), 1e-9)[:, None]
        t = np.clip(t, 0, 1)
        e = np.hypot(px - a[s, :1] - t * d[:, :1], py - a[s, 1:2] - t * d[:, 1:2]) - half[s, None]
        gap = e - verge[s, None]
        ok = (gap < BLEND) & (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        cell = (row * nx + col)[ok]
        weight = (np.maximum(e[ok], 0) + 0.5) ** -8.0          # each road keeps its own height almost to the middle between two
        top += np.bincount(cell, weight * (a[s, 2:] + t * d[:, 2:])[ok], x.size)
        bottom += np.bincount(cell, weight, x.size)
        np.minimum.at(near, cell, gap[ok])
    f = np.clip(near / BLEND, 0, 1)
    alpha = np.where(bottom > 0, 1 - f * f * (3 - 2 * f), 0.0)
    road_z = np.where(bottom > 0, top / np.maximum(bottom, 1e-12), 0)
    w.land = (w.land.ravel() * (1 - alpha) + road_z * alpha).reshape(x.shape)
    return near.reshape(x.shape)


def _pads(w: World, pts, beyond) -> None:
    """Level the ground under and around each building, without touching roads."""
    if not w.buildings:
        return
    which, dist = _distance(pts, [b.poly for b in w.buildings], 7.0)
    land, on = w.land.ravel(), dist < 2.6
    n = len(w.buildings)
    pad = np.bincount(which[on], land[on], n) / np.maximum(np.bincount(which[on], minlength=n), 1)
    seen = np.bincount(which[on], minlength=n) > 0
    polys = np.array([b.poly for b in w.buildings], object)
    i, j = shapely.STRtree(polys).query(polys, predicate="dwithin", distance=5.0)
    k = (i != j) & seen[i] & seen[j]
    i, j, own = i[k], j[k], pad.copy()
    beside = np.bincount(i, minlength=n)
    for _ in range(12):                                      # neighbours agree, or the gap between them becomes a ramp
        pad = (own + np.bincount(i, pad[j], n)) / (1 + beside)
    f = np.clip((dist - 3.6) / 3.4, 0, 1)
    f = (1 - f) * np.clip((beyond.ravel() - 0.3) / 2.5, 0, 1)
    land = (land + np.clip(pad[which] - land, -3.0, 3.0) * f).reshape(w.land.shape)
    _relax(w, land, ((beyond.ravel() < 0) | on).reshape(land.shape))


def _relax(w: World, land, fixed) -> None:
    """Smooth the banks between roads and pads, which stay as they are."""
    for _ in range(10):
        p = np.pad(land, 1, mode="edge")
        mean = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
        land = np.where(fixed, land, 0.3 * land + 0.7 * mean)
    w.land = land
