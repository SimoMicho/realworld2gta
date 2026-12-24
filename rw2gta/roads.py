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
    return unary_union(out)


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
    inside = roadway.buffer(-0.12)
    painted["mark_white"] += white
    return {c: unary_union(v).intersection(inside) for c, v in painted.items() if v}, crossings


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
            out += [(n * lane / 2, False, centre), (-n * lane / 2, False, "mark_white")]
        return out
    if rank < 2:
        return out
    if yellow:
        out += [(-0.12, False, centre), (0.12, False, centre)]
    else:
        out.append((0.0, rank < 5, centre))
    n = max(1, int(hw / 3.2))
    lane = min(3.6, (hw - 0.3) / n)
    for side in (1, -1):
        out += [(side * i * lane, True, "mark_white") for i in range(1, n)]
        if rank >= 3 and hw - n * lane > 0.2:
            out.append((side * n * lane, False, "mark_white"))
    return out


def _lane_lines(r: Road, blocks, yellow):
    out = {"mark_white": [], "mark_yellow": []}
    end, free, at = stations(r.line)[-1], [], 0.0
    for a, b in sorted(blocks):
        if a > at:
            free.append((at, a))
        at = max(at, b)
    free.append((at, end))
    on, period = (3.0, 9.0) if yellow else (3.0, 7.5)
    for shift, dashed, colour in lane_plan(r, yellow):
        for a, b in free:
            if b - a < 2:
                continue
            if dashed:
                spans = [(s, s + on) for s in np.arange(math.ceil(a / period) * period, b - on, period)]
            else:
                spans = [(a, b)]
            out[colour] += [strip(r.line, s, e, shift, 0.13) for s, e in spans]
    return out


# ---------------------------------------------------------------- parking and driveways

def parking(w: World, roadway, blocked):
    """(asphalt lots, marked bays [(polygon, origin, angle)]). Bays follow the mapped aisles."""
    lots = unary_union([a.poly for a in w.areas if a.cls == "parking"])
    aisles = sorted((r for r in w.roads if _aisle(r) and not r.bridge and not r.tunnel), key=lambda r: -stations(r.line)[-1])
    paved = unary_union([lots] + [_corridor(r, AISLE - r.width / 2) for r in aisles])
    paved = paved.buffer(2).buffer(-2).difference(roadway).difference(blocked)
    free = unary_union([lots, *[LineString(r.line).buffer(AISLE, cap_style="flat") for r in aisles]]).intersection(paved)
    bays = []

    def mark(rect, origin, angle):
        got = rect.intersection(free)
        for other, *_ in bays:
            if other.intersects(rect):
                got = got.difference(other)
        if got.area > 60:
            bays.append((got, origin, angle))

    for r in aisles:
        c = shapely.get_coordinates(LineString(r.line).simplify(0.8))
        for a, b in zip(c[:-1], c[1:]):
            length = np.hypot(*(b - a))
            if length > 9:
                mark(strip(np.array((a, b)), 0, length, 0, 2 * AISLE), a, math.atan2(*(b - a)[::-1]))
    rest = free.difference(unary_union([b[0] for b in bays]))
    for p in shapely.get_parts(rest.buffer(-3).buffer(3)):
        if p.area < 250 or p.geom_type != "Polygon":
            continue
        c = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
            c = np.roll(c, -1, axis=0)
        along, across = c[1] - c[0], c[3] - c[0]
        if np.hypot(*across) > 11:
            mark(p, c[0] + across / np.hypot(*across) * AISLE, math.atan2(*along[::-1]))
    return paved, bays


def driveways(w: World, roadway, footprints):
    """(driveways, garden paths) from houses straight to their street."""
    streets = [LineString(r.line) for r in w.roads if r.cls in STREETS and not r.bridge and not r.tunnel]
    half = [r.width / 2 for r in w.roads if r.cls in STREETS and not r.bridge and not r.tunnel]
    if not streets:
        return EMPTY, EMPTY
    tree, houses = shapely.STRtree(streets), shapely.STRtree([b.poly for b in w.buildings])
    drives, paths = [], []
    for i, b in enumerate(w.buildings):
        if b.kind != "house" or b.poly.area < 45:
            continue
        near = tree.query_nearest(b.poly, max_distance=32, all_matches=False)
        if not len(near):
            continue
        k = int(near[0])
        wall = shapely.get_coordinates(b.poly.centroid)[0]
        kerb = shapely.get_coordinates(streets[k].interpolate(streets[k].project(b.poly.centroid)))[0]
        d = kerb - wall
        reach = np.hypot(*d)
        gap = b.poly.distance(streets[k]) - half[k]
        if gap < 2.5 or reach < 3:
            continue
        d /= reach
        side = np.array((-d[1], d[0]))
        c = shapely.get_coordinates(b.poly.exterior) - wall
        lo, hi = (c @ side).min(), (c @ side).max()

        def lane(at, width):
            line = LineString([wall + side * at, wall + side * at + d * reach])
            band = line.buffer(width / 2, cap_style="flat")
            clear = not any(j != i for j in houses.query(band.buffer(0.3), predicate="intersects"))
            return band.difference(b.poly) if clear else None

        climb = abs(float(w.height(*(wall + d * (reach - gap - half[k])))) - float(w.height(*kerb))) / gap
        if climb < 0.5:
            paths.append(lane(0.0, 1.3))
        if gap > 4.5 and hi - lo > 6.5 and climb < 0.25:
            first = hi - 1.7 if (i * 7919) % 2 else lo + 1.7
            drives.append(lane(first, 3.0) or lane(lo + hi - first, 3.0))
    drives, paths = (unary_union([g for g in v if g is not None]) for v in (drives, paths))
    mapped = [_corridor(r, 1.6 - r.width / 2) for r in w.roads if r.subclass == "driveway" and not r.bridge and not r.tunnel]
    drives = unary_union([drives, *mapped]).difference(roadway).difference(footprints)
    # only pieces that reach a street or a sidewalk beside it make sense
    drives = [p for p in shapely.get_parts(drives) if p.area > 3]
    return unary_union(drives), paths.difference(roadway).difference(footprints)
