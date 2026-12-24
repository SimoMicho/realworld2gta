"""Street layout in plan: carriageways, sidewalks, painted markings, car parks and driveways.

Everything here is a 2D polygon. `ground` cuts all of them into one gapless mesh, so paint is
part of the road surface and cannot flicker against it. GTA traffic keeps right everywhere, and
so do the markings.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from . import yards
from .world import STREETS, Road, World

SIDEWALK = 2.2
CORNER = 2.5                 # curb return radius
RANK = {"motorway": 6, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2, "unclassified": 1, "residential": 1,
        "living_street": 0}
FOOT = {"footway", "pedestrian", "cycleway", "steps"}
TRAIL = {"path", "track", "bridleway"}
STONE = {"paving_stones", "cobblestone", "sett"}
LOOSE = {"gravel", "dirt", "unpaved"}
ZEBRA = 3.0                  # length of a crossing along the road
AISLE = 8.3                  # half a parking module: half an aisle and one bay
BAY = 2 * AISLE / 6          # width of one bay
KERB = 3.0                   # half an aisle: where the bays begin
ISLAND = 13                  # every so many bays of a long row is a planted island
EMPTY = Polygon()


def yellow_centre(w: World) -> bool:
    """North America paints yellow between opposing traffic, most other places white."""
    return -170 < w.lon0 < -52 and 14 < w.lat0 < 73


def stations(line) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))


def offset(line, d):
    """Polyline moved to its left by d, mitred at the vertices."""
    t = np.diff(line, axis=0)
    t = t / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    n = np.column_stack((-t[:, 1], t[:, 0]))
    m = np.vstack((n[:1], n[:-1] + n[1:], n[-1:]))
    m /= np.maximum(np.hypot(*m.T), 1e-6)[:, None]
    cos = np.concatenate(([1.0], np.clip((m[1:-1] * n[1:]).sum(1), 0.5, 1), [1.0]))
    return line + m * (d / cos)[:, None]


def section(line, a, b):
    """Part of a polyline between two stations."""
    s = stations(line)
    at = np.concatenate(([a], s[(s > a + 0.05) & (s < b - 0.05)], [b]))
    return np.column_stack((np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])))


def strip(line, a, b, shift, width) -> Polygon:
    c = section(line, a, b)
    p = Polygon(np.vstack((offset(c, shift + width / 2), offset(c, shift - width / 2)[::-1])))
    return p if p.is_valid else p.buffer(0)


def _aisle(r: Road) -> bool:
    return r.subclass == "parking_aisle"


def _corridor(r: Road, extra=0.0):
    return LineString(r.line).buffer(r.width / 2 + extra, quad_segs=4)


def by_surface(w: World):
    """(stone, unpaved) carriageways and (stone) footways, and whether stone is the local habit for sidewalks."""
    own = [r for r in w.roads if not r.tunnel and not r.bridge]
    pick = lambda drivable, kinds: unary_union([_corridor(r, CORNER / 2 if drivable else 0.0) for r in own
                                                if r.drivable == drivable and r.surface in kinds])
    known = [r.surface in STONE for r in own if r.cls in STREETS and r.surface]
    return pick(True, STONE), pick(True, LOOSE), pick(False, STONE), len(known) > 5 and sum(known) > 0.4 * len(known)


def carriageways(w: World):
    """All carriageways as one polygon with rounded corners."""
    own = [r for r in w.roads if r.drivable and not r.tunnel and not r.bridge]
    streets = unary_union([_corridor(r) for r in own if not _aisle(r) and r.subclass != "driveway"])
    return streets.buffer(CORNER, quad_segs=3).buffer(-CORNER, quad_segs=3).intersection(w.extent).simplify(0.12)


def sidewalks(w: World):
    """Mapped sidewalks where the data has them, otherwise a strip along both sides of each street."""
    mapped = [LineString(r.line) for r in w.roads if r.subclass == "sidewalk" and not r.bridge and not r.tunnel]
    tree = shapely.STRtree(mapped)
    out = [g.buffer(1.0, quad_segs=2) for g in mapped]
    out += [_corridor(r) for r in w.roads if r.cls in FOOT and r.subclass not in ("sidewalk", "crosswalk")
            and not r.bridge and not r.tunnel]
    for r in w.roads:
        if r.cls not in STREETS or r.bridge or r.tunnel:
            continue
        length = stations(r.line)[-1]
        n = max(1, round(length / 25))
        for side in (1, -1):
            for k in range(n):
                a, b = k * length / n, (k + 1) * length / n
                probe = LineString(offset(section(r.line, a, b), side * (r.width / 2 + 4)))
                near = tree.query(probe, predicate="dwithin", distance=3.0)
                if sum(mapped[i].intersection(probe.buffer(3.6)).length for i in near) < 0.5 * probe.length:
                    out.append(strip(r.line, a, b, side * (r.width / 2 + SIDEWALK / 2 - 0.2), SIDEWALK + 0.4))
        for p, (i, j) in ((r.line[0], (1, 0)), (r.line[-1], (-1, -2))):   # round the corners between strips
            if not len(tree.query(shapely.Point(p), predicate="dwithin", distance=r.width / 2 + 7)):
                out.append(shapely.Point(p).buffer(r.width / 2 + SIDEWALK, quad_segs=4))
    out = unary_union(out)
    return out.buffer(-0.4, join_style="mitre").buffer(0.4, join_style="mitre")      # without slivers


def trails(w: World):
    return unary_union([_corridor(r) for r in w.roads if r.cls in TRAIL and not r.bridge and not r.tunnel])


# ---------------------------------------------------------------- markings

def _arms(w: World, main: list[int]):
    """Street ends meeting at each junction: {connector: [(road, station, +1 or -1, unit direction)]}."""
    nodes: dict[str, list] = {}
    for k in main:
        r = w.roads[k]
        s = stations(r.line)
        for c, f in r.connectors:
            at = f * s[-1]
            for way in (1, -1):
                far = at + way * min(8.0, s[-1])
                if (s[-1] - at if way > 0 else at) < 1:
                    continue
                p, q = (np.array([np.interp(v, s, r.line[:, i]) for i in (0, 1)]) for v in (at, far))
                nodes.setdefault(c, []).append((k, at, way, (q - p) / max(np.hypot(*(q - p)), 1e-6)))
    return {c: a for c, a in nodes.items() if len(a) > 2}


def _trim(w, arm, arms):
    """Distance along an arm from the junction centre to where the crossing street's curbs end."""
    k, _, _, d = arm
    hw, out = w.roads[k].width / 2, 0.0
    for other in arms:
        cos = float(np.clip(d @ other[3], -1, 1))
        if other is arm or cos < -0.87:
            continue
        sin = max(math.sqrt(1 - cos * cos), 0.3)
        out = max(out, w.roads[other[0]].width / 2 / sin + max(cos, 0) / sin * hw)
    return min(out, 24.0) + 1.0


def markings(w: World, roadway) -> tuple[dict, list]:
    """Painted lines {"mark_white", "mark_yellow"} and crossings [(polygon, road angle)]."""
    main = [k for k, r in enumerate(w.roads) if r.cls in RANK and not r.tunnel]
    if not main:
        return {}, []
    yellow = yellow_centre(w)
    blocked = {k: [] for k in main}
    zebra = {k: [] for k in main}
    lines = {k: LineString(w.roads[k].line) for k in main}
    tree = shapely.STRtree([lines[k] for k in main])
    signs = {c: np.array([shapely.Point(f.x, f.y) for f in w.features if f.cls == c], object) for c in ("stop", "traffic_signals")}
    near = lambda c, p, d: len(signs[c]) and shapely.dwithin(signs[c], p, d).any()
    busy = shapely.STRtree([a.poly for a in w.areas if a.cls in ("retail", "commercial")])
    for f in w.roads:
        if f.subclass != "crosswalk":
            continue
        walk = LineString(f.line)
        for q in tree.query(walk, predicate="intersects"):
            k = main[q]
            p = walk.intersection(lines[k]).centroid
            at = lines[k].project(p)
            if (RANK[w.roads[k].cls] >= 2 or near("traffic_signals", p, 25) or len(busy.query(p, predicate="within"))) \
                    and all(abs(at - o) > 5 for o in zebra[k]) and not w.roads[k].bridge:
                zebra[k].append(at)

    white, painted = [], {"mark_white": [], "mark_yellow": []}
    for arms in _arms(w, main).values():
        p = shapely.Point(LineString(w.roads[arms[0][0]].line).interpolate(arms[0][1]))
        signal, stop = near("traffic_signals", p, 25), near("stop", p, 25)
        top = max(RANK[w.roads[a[0]].cls] for a in arms)
        trims = [_trim(w, a, arms) for a in arms]
        found = [[abs(at - a[1]) for at in zebra[a[0]] if 0 < (at - a[1]) * a[2] < t + 13] for a, t in zip(arms, trims)]
        for arm, trim, own in zip(arms, trims, found):
            k, at, way, _ = arm
            r = w.roads[k]
            length = stations(r.line)[-1]
            room = (length - at if way > 0 else at) - trim
            if not own and not any(found) and room > 12 and r.cls in STREETS and not r.bridge \
                    and (signal or (top >= 2 and RANK[r.cls] >= 2)):
                own = [trim + 0.4 + ZEBRA / 2]
                zebra[k].append(at + way * own[0])
            line_at = max(trim, max(own) + ZEBRA / 2 + 1.0) if own else trim
            towards = not r.oneway or way < 0
            if towards and room > 8 and (signal or stop or own or RANK[r.cls] < top) and not r.bridge:
                hw = r.width / 2
                a, b = sorted((at + way * line_at, at + way * (line_at + 0.4)))
                shift, width = (0.0, 2 * hw - 0.5) if r.oneway else (way * hw / 2, hw - 0.35)
                white.append(strip(r.line, a, b, shift, width))
                line_at += 0.4
            blocked[k].append(tuple(sorted((at, at + way * line_at))))

    crossings = []
    for k, spots in zebra.items():
        r = w.roads[k]
        length = stations(r.line)[-1]
        for at in spots:
            blocked[k].append((at - ZEBRA / 2 - 1, at + ZEBRA / 2 + 1))
            a, b = max(0.0, at - ZEBRA / 2), min(length, at + ZEBRA / 2)
            if b - a < 1.5:
                continue
            c = section(r.line, a, b)[[0, -1]]                # straight bars, also in a bend
            crossings.append((strip(c, 0, stations(c)[-1], 0, r.width - 0.5).intersection(roadway),
                              math.atan2(*(c[1] - c[0])[::-1])))
    for k in main:
        if w.roads[k].bridge:
            continue
        got = _lane_lines(w.roads[k], blocked[k], yellow)
        others = [strip(w.roads[j].line, 0, stations(w.roads[j].line)[-1], 0, w.roads[j].width - 0.3)
                  for j in (main[q] for q in tree.query(lines[k], predicate="dwithin", distance=12)) if j != k]
        shape = unary_union([o for o in others if o.is_valid]) if others else EMPTY
        for colour, polys in got.items():
            if polys:
                painted[colour].append(unary_union(polys).difference(shape))
    for k, seam in _dividers(w, main):
        lane = _lane_lines(w.roads[k], blocked[k], yellow, [(seam, False, "mark_yellow" if yellow else "mark_white")])
        for colour, polys in lane.items():
            painted[colour] += polys
    inside = roadway.buffer(-0.12)
    painted["mark_white"] += white
    return {c: unary_union(v).intersection(inside) for c, v in painted.items() if v}, crossings


def _dividers(w: World, main):
    """Left edge line of one-way carriageways beside their counterpart: [(road, offset at each station)].

    Halves of a street that touch thereby get the usual double line between them.
    """
    own = [k for k in main if w.roads[k].oneway and not w.roads[k].bridge]
    lines = [LineString(w.roads[k].line) for k in own]
    tree = shapely.STRtree(lines)
    out = []
    for k, line in zip(own, lines):
        r = w.roads[k]
        at = np.linspace(0, line.length, max(2, round(line.length / 6)) + 1)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        gap = np.full(len(p), np.nan)
        for q in tree.query(line, predicate="dwithin", distance=30.0):
            o = w.roads[own[q]]
            if own[q] == k:
                continue
            s = shapely.line_locate_point(lines[q], shapely.points(p))
            a = shapely.get_coordinates(shapely.line_interpolate_point(lines[q], s))
            b = shapely.get_coordinates(shapely.line_interpolate_point(lines[q], np.minimum(s + 1.0, lines[q].length)))
            c = shapely.get_coordinates(shapely.line_interpolate_point(lines[q], np.maximum(s - 1.0, 0)))
            to, way = a - p, b - c
            left = t[:, 0] * to[:, 1] - t[:, 1] * to[:, 0]
            along = np.abs((t * to).sum(1))
            facing = (t * way).sum(1) < -0.8 * np.hypot(*way.T)
            ok = facing & (left > 2.0) & (along < 0.3 * left + 0.5)
            share = left * r.width / (r.width + o.width) - 0.12       # touching halves share the space
            gap = np.where(ok, np.fmin(gap, np.minimum(share, r.width / 2 - 0.2)), gap)
        for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(np.isnan(gap))) + 1):
            if len(run) > 2 and not np.isnan(gap[run[0]]):
                out.append((k, (at[run], gap[run])))
    return out


LANE_WIDTH = 4.0            # narrowest lane the game knows, see traffic.NARROW_LANE


def lane_plan(r: Road, yellow: bool):
    """Lines of a road as (offset to the left, dashed, colour)."""
    rank, hw = RANK.get(r.cls, 0), r.width / 2
    centre = "mark_yellow" if yellow else "mark_white"
    out = []
    if r.oneway:
        n = max(1, round((r.width - 1) / 3.5))
        lane = min(3.6, (r.width - 0.6) / n)
        if rank >= 2:
            out += [((i - n / 2) * lane, True, "mark_white") for i in range(1, n)]
        if rank >= 4:
            out += [(-n * lane / 2, False, "mark_white")]
        return out
    if rank < 2:
        return out
    if yellow:
        out += [(-0.12, False, centre), (0.12, False, centre)]
    else:
        out.append((0.0, rank < 5, centre))
    n = max(1, int((hw + 0.4) / LANE_WIDTH))                 # as many as `traffic.lanes` sends cars along
    lane = (hw - 0.4) / n                                    # the edge line stays at the kerb: a wide shoulder looks like a lane
    for side in (1, -1):
        out += [(side * i * lane, True, "mark_white") for i in range(1, n)]
        if rank >= 5:
            out.append((side * n * lane, False, "mark_white"))
    return out


def _lane_lines(r: Road, blocks, yellow, plan=None):
    out = {"mark_white": [], "mark_yellow": []}
    end, free, at = stations(r.line)[-1], [], 0.0
    for a, b in sorted(blocks):
        if a > at:
            free.append((at, a))
        at = max(at, b)
    free.append((at, end))
    on, period = (3.0, 9.0) if yellow else (3.0, 7.5)
    for shift, dashed, colour in plan or lane_plan(r, yellow):
        for a, b in free:
            if isinstance(shift, tuple):                     # an offset that varies along the road
                at, by = shift
                a, b = max(a, at[0]), min(b, at[-1])
                if b - a > 2:
                    s = np.concatenate(([a], at[(at > a + 0.1) & (at < b - 0.1)], [b]))
                    line = LineString(r.line)
                    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
                    t = np.gradient(p, axis=0)
                    n = np.column_stack((-t[:, 1], t[:, 0])) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
                    out[colour].append(LineString(p + n * np.interp(s, at, by)[:, None]).buffer(0.065, cap_style="flat", join_style="mitre"))
                continue
            if b - a < 2:
                continue
            if dashed:
                spans = [(s, s + on) for s in np.arange(math.ceil(a / period) * period, b - on, period)]
            else:
                spans = [(a, b)]
            out[colour] += [strip(r.line, s, e, shift, 0.13) for s, e in spans]
    return out


# ---------------------------------------------------------------- parking and driveways

def _bay_grid(region, lanes, origin, angle):
    """Whole bays of the parking module that fit into `region` with a free aisle in front.

    Returns (bays as (n, 4, 2) corners, row number, place in the row). Runs under three bays are left out.
    """
    u = np.array((math.cos(angle), math.sin(angle)))
    v = np.array((-u[1], u[0]))
    c = shapely.get_coordinates(region) - origin
    ks = np.arange(math.floor((c @ u).min() / BAY), math.ceil((c @ u).max() / BAY))
    ms = np.arange(math.floor((c @ v).min() / (2 * AISLE)), math.ceil((c @ v).max() / (2 * AISLE)) + 1)
    if len(ks) * len(ms) > 20000:
        return np.zeros((0, 4, 2)), np.zeros(0, int), np.zeros(0, int)
    k, m, side = (a.ravel() for a in np.meshgrid(ks, ms, (-1, 1), indexing="ij"))

    def cells(near, far):
        s, d = np.stack((k, k + 1, k + 1, k), 1) * BAY, np.stack((near, near, far, far))[None] * side[:, None] + m[:, None] * 2 * AISLE
        return origin + s[..., None] * u + d[..., None] * v

    room = region.buffer(0.08)
    shapely.prepare(room)
    shapely.prepare(lanes)
    bays = cells(KERB, AISLE)
    ok = shapely.covers(room, shapely.polygons(bays))
    ok[ok] = shapely.covers(lanes, shapely.polygons(cells(0.3, KERB)[ok]))
    row = m * 2 + (side > 0)
    keep = np.zeros(len(k), bool)
    for r in np.unique(row[ok]):
        i = np.flatnonzero(ok & (row == r))
        i = i[np.argsort(k[i])]
        for run in np.split(i, np.flatnonzero(np.diff(k[i]) != 1) + 1):
            if len(run) > 2:
                keep[run] = True
    return bays[keep], row[keep], k[keep]


def stalls(region, lanes, rows=()):
    """Marked bays [(polygon, origin, angle)] and planted islands [polygon] for the free ground of a car park.

    `rows` are known aisles as (origin, angle, length); what they leave over gets rows along its longest side.
    """
    bays, islands, taken = [], [], []

    def put(got, origin, angle):
        corners, row, k = got
        green = (k % ISLAND == 0) & (np.bincount(np.unique(row, return_inverse=True)[1])[np.unique(row, return_inverse=True)[1]] > ISLAND)
        cells = shapely.polygons(corners)
        taken.append(unary_union(cells))
        islands.extend(p.buffer(-0.12, join_style="mitre") for p in cells[green])
        if (~green).any():
            bays.append((unary_union(cells[~green]), origin, angle))

    for origin, angle, length in rows:
        u, v = np.array((math.cos(angle), math.sin(angle))), np.array((-math.sin(angle), math.cos(angle)))
        band = Polygon((origin + v * AISLE, origin - v * AISLE, origin - v * AISLE + u * length, origin + v * AISLE + u * length))
        here = region.intersection(band).difference(unary_union(taken).buffer(-0.05) if taken else EMPTY)
        if here.area > 60:
            got = _bay_grid(here, lanes, origin, angle)
            if len(got[0]):
                put(got, origin, angle)
    rest = region.difference(unary_union([*taken, *(LineString((o, o + np.array((math.cos(a), math.sin(a))) * n)).buffer(KERB) for o, a, n in rows)]))
    for p in shapely.get_parts(rest.buffer(-1.5, join_style="mitre").buffer(1.5, join_style="mitre")):
        if p.geom_type != "Polygon" or p.area < 160:
            continue
        c = shapely.get_coordinates(p.simplify(0.5).exterior)
        e = np.diff(c, axis=0)
        size, turn = np.hypot(*e.T), np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90
        near = np.abs((turn[:, None] - turn[None] + 45) % 90 - 45) < 6
        main = math.radians(turn[int((near * size[None]).sum(1).argmax())])
        best, where = None, None
        for angle in (main, main + math.pi / 2):
            v = np.array((-math.sin(angle), math.cos(angle)))
            for shift in np.arange(0, 2 * AISLE, 1.2):
                got = _bay_grid(p, lanes, c[0] + v * shift, angle)
                if best is None or len(got[0]) > len(best[0]):
                    best, where = got, (c[0] + v * shift, angle)
        if best is not None and len(best[0]) > 3:
            put(best, *where)
    return bays, islands


def parking(w: World, roadway, blocked):
    """(asphalt lots, marked bays, planted islands) of the mapped car parks. Bays follow the mapped aisles."""
    lots = unary_union([a.poly for a in w.areas if a.cls == "parking"])
    aisles = sorted((r for r in w.roads if _aisle(r) and not r.bridge and not r.tunnel), key=lambda r: -stations(r.line)[-1])
    paved = unary_union([lots] + [_corridor(r, AISLE - r.width / 2) for r in aisles])
    paved = paved.buffer(2).buffer(-2).difference(roadway).difference(blocked)
    free = unary_union([lots, *[LineString(r.line).buffer(AISLE, cap_style="flat") for r in aisles]]).intersection(paved)
    rows = []
    for r in aisles:
        c = shapely.get_coordinates(LineString(r.line).simplify(0.8))
        rows += [(a, math.atan2(*(b - a)[::-1]), float(np.hypot(*(b - a)))) for a, b in zip(c[:-1], c[1:]) if np.hypot(*(b - a)) > 9]
    return paved, *stalls(free, unary_union([paved, roadway]).buffer(0.05), rows)


def drives(w: World, roadway, footprints):
    """(drives, garden paths) of the houses, together with the driveways the map knows."""
    ours, paths = yards.pave(w)
    mapped = [_corridor(r, 1.6 - r.width / 2) for r in w.roads if r.subclass == "driveway" and not r.bridge and not r.tunnel]
    ours = unary_union([ours, *mapped]).difference(roadway).difference(footprints)
    ours = [p for p in shapely.get_parts(ours) if p.area > 3]
    return unary_union(ours), paths.difference(roadway).difference(footprints)
