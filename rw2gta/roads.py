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

from . import junctions, lanes, rail, yards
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
    streets = unary_union([_corridor(r) for r in own if not _aisle(r) and r.subclass != "driveway"] + _tapered(w) + junctions.middles(w) + [curves(w)])
    whole = streets.buffer(CORNER, quad_segs=3).buffer(-CORNER, quad_segs=3).intersection(w.extent).simplify(0.12)
    return whole.difference(shapely.union_all(medians(w, streets, whole)))


def medians(w: World, streets, whole) -> list:
    """Narrow slabs between the halves of a divided street, which rounding the corners would pave over: about a metre is enough for one."""
    ways = [r for r in w.roads if r.oneway and r.cls in STREETS and not r.bridge and not r.tunnel and len(r.line) > 1]
    if not ways:
        return []
    tree, out = shapely.STRtree([LineString(r.line) for r in ways]), []
    gaps = whole.difference(streets.buffer(0.02)).buffer(-0.5, join_style="mitre").buffer(0.5, join_style="mitre")
    for p in shapely.get_parts(gaps):
        if p.geom_type != "Polygon" or p.area < 46 or p.length < 60:
            continue
        c = p.representative_point()
        found = []
        for k in tree.query(c, predicate="dwithin", distance=11.0):
            s = tree.geometries[k].project(c)
            a, b = (np.array(tree.geometries[k].interpolate(max(0.0, s + d)).coords[0]) for d in (-1, 1))
            found.append((b - a) / max(np.hypot(*(b - a)), 1e-6))
        if not any(u @ v < -0.9 for u in found for v in found):
            continue
        across = []                                          # it ends before the stop line and the people who cross
        for r in (ways[k] for k in tree.query(p, predicate="dwithin", distance=14.0)):
            if max(abs((r.line[-1] - r.line[0]) @ u) for u in found) < 0.6 * np.hypot(*(r.line[-1] - r.line[0])):
                across.append(_corridor(r, 7.6))
        for q in shapely.get_parts(p.difference(unary_union(across)) if across else p):
            if q.geom_type == "Polygon" and q.area >= 46:
                out.append(q)
    return out


def curves(w: World):
    """The ground cars sweep when they turn, see `turns`: kerbs lie outside of it, or traffic would drive over the pavement at every corner."""
    paths = [p for p in getattr(w, "turns", None) or ()]
    if not paths:
        return EMPTY
    houses = shapely.STRtree([b.poly for b in w.buildings if b.min_height < 4.0])
    paths = np.array(paths, object)
    near = np.unique(houses.query(paths, predicate="dwithin", distance=1.5)[1])
    swept = shapely.union_all(shapely.buffer(paths, -0.25, quad_segs=2))
    return swept.difference(shapely.union_all(shapely.buffer(houses.geometries[near], 1.5, quad_segs=2))) if len(near) else swept


WALK = 2.0                   # width of a mapped sidewalk
SETTLED = 45.0               # a street without houses this close has no pavement unless the data says so


def sidewalks(w: World, roadway=None, decks=()):
    """Mapped sidewalks where the data has them, otherwise a strip along both sides of each street that has houses.

    A mapped one that would lie under the carriageway or cling to its kerb is laid along the kerb instead.
    """
    walks = [r for r in w.roads if r.subclass == "sidewalk" and not r.bridge and not r.tunnel and len(r.line) > 1]
    mapped = [LineString(r.line) for r in walks]
    out = [g.buffer(WALK / 2, quad_segs=2) for g in mapped]
    if roadway is not None and mapped:
        close = shapely.union_all(mapped).intersection(roadway.buffer(1.6))
        close = shapely.union_all([_beside(w, p) for p in shapely.get_parts(close) if p.geom_type == "LineString"])
        if not close.is_empty:
            out.append(close.buffer(4.2, cap_style="flat", quad_segs=2).intersection(roadway.buffer(WALK + 0.2, quad_segs=3)))
    out += [_corridor(r) for r in w.roads if r.cls in FOOT and r.subclass not in ("sidewalk", "crosswalk", "cycle_crossing")
            and not r.bridge and not r.tunnel]
    homes = shapely.STRtree([b.poly for b in w.buildings])
    beside = [LineString(r.line) for r in w.roads if r.cls in FOOT | {"path"} and r.subclass not in ("crosswalk", "cycle_crossing")
              and not r.bridge and not r.tunnel and len(r.line) > 1]        # many sidewalks are only called footways
    tree = shapely.STRtree(beside)
    bare = shapely.STRtree(w.bare)
    for r in w.roads:
        if r.cls not in STREETS or r.bridge or r.tunnel or len(r.line) < 2:
            continue
        length = stations(r.line)[-1]
        n, made = max(1, round(length / 25)), False
        for side in (1, -1):
            told = _walk_tag(r.tags, side)
            if told == "no" or r.subclass == "link" and told is None:
                continue
            for k in range(n):
                a, b = k * length / n, (k + 1) * length / n
                band = strip(r.line, a, b, side * (r.width / 2 + 5.0), 12.0)
                near = tree.query(band, predicate="intersects")
                if sum(beside[i].intersection(band).length for i in near) > 0.5 * (b - a):
                    continue
                if told is None and w.bare:                   # the aerial photo shows none
                    edge = section_line(r.line, a, b).offset_curve(side * (r.width / 2 + 1.2))
                    if sum(w.bare[i].intersection(edge).length for i in bare.query(edge, predicate="intersects")) > 0.5 * edge.length:
                        continue
                if told is None and not len(homes.query(section_line(r.line, a, b), predicate="dwithin", distance=r.width / 2 + SETTLED)):
                    continue
                made = True
                out.append(strip(r.line, a, b, side * (r.width / 2 + SIDEWALK / 2 - 0.2), SIDEWALK + 0.4))
        if made:
            for p in (r.line[0], r.line[-1]):                # round the corners between strips
                if not len(tree.query(shapely.Point(p), predicate="dwithin", distance=r.width / 2 + 9)):
                    out.append(shapely.Point(p).buffer(r.width / 2 + SIDEWALK, quad_segs=4))
    out = unary_union(out + _landings(w, decks))
    swept = curves(w)
    if not swept.is_empty and not out.is_empty:              # and follows the kerb around a corner
        out = unary_union([out, swept.buffer(1.9, quad_segs=3).intersection(out.buffer(2.0, quad_segs=2))])
    return out.buffer(-0.4, join_style="mitre").buffer(0.4, join_style="mitre")      # without slivers


def _landings(w: World, decks, reach=14.0):
    """The pavements of a road bridge go on beside the street it leads to."""
    ends: dict[str, float] = {}
    for d in decks:
        if d.road.drivable and d.walk > 1:
            for c, f in d.road.connectors:
                if f < 1e-6 or f > 1 - 1e-6:
                    ends[c] = max(ends.get(c, 0.0), d.edge)
    out = []
    for r in w.roads:
        if r.cls not in STREETS or r.bridge or r.tunnel or len(r.line) < 2:
            continue
        for c, f in r.connectors:
            if c in ends and (f < 1e-6 or f > 1 - 1e-6) and ends[c] > r.width / 2 + 0.8:
                long = stations(r.line)[-1]
                a, b = (0.0, min(reach, long)) if f < 0.5 else (max(0.0, long - reach), long)
                wide = ends[c] - r.width / 2 + 0.3
                out += [strip(r.line, a, b, side * (r.width / 2 + wide / 2 - 0.1), wide + 0.2) for side in (1, -1)]
    return out


def section_line(line, a, b) -> LineString:
    return LineString(section(line, a, b))


def _beside(w, line):
    """The parts of a walk that run along a kerb, without those that cross a street."""
    if getattr(w, "_street_tree", None) is None:
        w._street_roads = [r for r in w.roads if r.drivable and len(r.line) > 1]
        w._street_tree = shapely.STRtree([LineString(r.line) for r in w._street_roads])
    over = [_corridor(w._street_roads[i], 0.3) for i in w._street_tree.query(line, predicate="intersects")]
    rest = line.difference(unary_union(over)) if over else line
    return shapely.union_all([p for p in shapely.get_parts(rest) if p.length > 3])


def _walk_tag(tags, side) -> str | None:
    """What the data says about the pavement on the left (1) or right (-1) side: "yes", "no" (or drawn as a line of its own) or None."""
    way = "left" if side > 0 else "right"
    v = tags.get(f"sidewalk:{way}") or tags.get("sidewalk:both") or tags.get("sidewalk")
    if v in ("no", "none", "separate") or v in ("left", "right") and v != way:
        return "no"
    return "yes" if v in ("yes", "both", way) else None


def walkovers(w: World):
    """Sidewalks that run on across the ways into yards and car parks, level with them."""
    ways = [r for r in w.roads if r.cls == "service" and not _aisle(r) and not r.bridge and not r.tunnel and len(r.line) > 1 and not r.tags.get("entrance")]
    streets = [_corridor(r, 0.6) for r in w.roads if r.cls in STREETS and not r.bridge and not r.tunnel and len(r.line) > 1]
    walks = [LineString(r.line).buffer(WALK / 2, cap_style="flat") for r in w.roads if r.subclass == "sidewalk" and not r.bridge and not r.tunnel and len(r.line) > 1]
    if not ways or not walks:
        return EMPTY
    return unary_union(walks).intersection(unary_union([_corridor(r, 2.0) for r in ways])).difference(unary_union(streets))


def ramps(w: World, roadway):
    """Where a footway meets a carriageway the kerb is dropped."""
    foot = [LineString(r.line) for r in w.roads if r.cls in FOOT | {"path"} and not r.bridge and not r.tunnel and len(r.line) > 1 and r.cls != "steps"]
    if not foot:
        return EMPTY
    hits = shapely.intersection(np.array(foot, object), roadway.boundary)
    spots = [p for p in shapely.get_parts(shapely.get_parts(hits)) if p.geom_type == "Point"]
    return unary_union([p.buffer(1.7, quad_segs=2) for p in spots]) if spots else EMPTY


def trails(w: World):
    return unary_union([_corridor(r) for r in w.roads if r.cls in TRAIL and not r.bridge and not r.tunnel])


# ---------------------------------------------------------------- markings

def tapers(w: World):
    """Where a street gets wider or narrower between junctions: [(road number of the narrower part, station of the joint,
    +1 or -1 along it, length, width there, how far the line between the directions moves)]."""
    ends: dict[str, list] = {}
    for k, r in enumerate(w.roads):
        if r.cls in RANK and not r.tunnel and len(r.line) > 1:
            for c, f in r.connectors:
                ends.setdefault(c, []).append((k, 0.0 if f < 1e-6 else stations(r.line)[-1] if f > 1 - 1e-6 else -1.0, f))
    out = []
    for pair in ends.values():
        if len(pair) != 2 or pair[0][0] == pair[1][0] or min(pair[0][1], pair[1][1]) < 0:
            continue
        (k, at, f), (o, _, g) = sorted(pair, key=lambda e: w.roads[e[0]].width)
        a, b = w.roads[k], w.roads[o]
        if b.width - a.width < 0.4 and not (a.layout and b.layout and abs(_middle(a) - _middle(b)) > 0.3):
            continue
        way, turned = 1 if f < 0.5 else -1, (f < 0.5) == (g < 0.5)
        shift = (-_middle(b) if turned else _middle(b)) - _middle(a) if a.layout and b.layout and not a.oneway and not b.oneway else 0.0
        out.append((k, at, way, min(0.8 * stations(a.line)[-1], max(8.0, 7 * (b.width - a.width))), b.width, shift))
    return out


def _middle(r: Road) -> float:
    return sum(r.layout.divide) / 2 if r.layout and not r.oneway else 0.0


def _tapered(w: World):
    """Ground of the tapers."""
    out = []
    for k, at, way, long, wide, _ in tapers(w):
        r = w.roads[k]
        if r.bridge:
            continue
        a, b = sorted((at, at + way * long))
        s = np.linspace(a, b, 7)
        line = LineString(r.line)
        c = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        if (np.hypot(*np.diff(c, axis=0).T) < 1e-3).any():
            continue
        t = np.abs(s - at) / long
        half = (wide + (r.width - wide) * t * t * (3 - 2 * t))[:, None] / 2
        n = offset(c, 1.0) - c
        p = Polygon(np.concatenate((c + n * half, (c - n * half)[::-1])))
        out.append(p if p.is_valid else p.buffer(0))
    return out + _forks(w)


def _forks(w: World, reach=22.0):
    """Ground where a street divides into two carriageways, which would leave a bulge and a notch."""
    out = []
    for arms in junctions.forks(w):
        ends = []
        for a in arms:
            r, long = a.road, min(reach if a.road.oneway else 1.0, a.free)
            p = shapely.get_coordinates(shapely.line_interpolate_point(LineString(r.line), [a.at, a.at + a.way * long]))
            u = (p[1] - p[0]) / max(np.hypot(*(p[1] - p[0])), 1e-6)
            n = np.array((-u[1], u[0])) * r.width / 2
            q = p[1] if r.oneway else p[0]
            ends += [q + n, q - n]
        if not any(a.road.bridge for a in arms):
            out.append(shapely.MultiPoint(ends).convex_hull)
    return out


def _arrow(turns) -> Polygon | None:
    """Painted arrow 5 m long in its own frame: x ahead, y to the left."""
    side = {"left": 1, "slight_left": 1, "sharp_left": 1, "reverse": 1, "right": -1, "slight_right": -1, "sharp_right": -1}
    parts = []
    if "through" in turns:
        parts += [shapely.box(0, -0.08, 3.4, 0.08), Polygon(((3.3, -0.33), (5.0, 0), (3.3, 0.33)))]
    for s in {side[t] for t in turns if t in side}:
        x = 1.6 if parts else 2.6                            # a branch leaves the shaft lower down
        parts += [shapely.box(0, -0.08, x, 0.08), Polygon(((x - 0.35, 0), (x + 0.05, 0), (x + 0.65, 0.62 * s), (x + 0.25, 0.62 * s))),
                  Polygon(((x + 0.05, 0.5 * s), (x + 1.25, 0.62 * s), (x + 0.45, 1.25 * s)))]
    return unary_union([p if p.is_valid else p.buffer(0) for p in parts]) if parts else None


def _band(line, a, b, lo, hi, lean):
    """A straight band across a road between two stations and two offsets to the left; `lean` metres further along for each metre to the left."""
    p, q = section(line, a, b)[[0, -1]]
    u = (q - p) / max(np.hypot(*(q - p)), 1e-9)
    at = lambda o, c: tuple(c + np.array((-u[1], u[0])) * o + u * lean * o)
    return Polygon((at(lo, p), at(hi, p), at(hi, q), at(lo, q)))


def _lean(line, at, walks) -> float:
    """How much people cross a road aslant at a station, see `_band`: in a sharp corner the crossing joins the walks of the other street."""
    p = line.interpolate(at)
    a, b = (np.array(line.interpolate(np.clip(at + d, 0, line.length)).coords[0]) for d in (-1, 1))
    u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    for q in walks.query(p, predicate="dwithin", distance=1.0):
        walk = walks.geometries[q]
        s = walk.project(p)
        c, d = (np.array(walk.interpolate(np.clip(s + e, 0, walk.length)).coords[0]) for e in (-4.5, 4.5))
        along, over = (d - c) @ u, (d - c) @ (-u[1], u[0])
        if abs(over) > 4 and abs(along / over) < 1.2:
            return 0.0 if abs(along / over) < 0.1 else float(np.clip(along / over, -0.7, 0.7))
    return 0.0


def _crossings(w: World, main, lines, tree):
    """Mapped crossings {road number: [(station, style)]} with style "zebra", "lines" or "" for unpainted, whether the area has them mapped,
    and the lean of those that people cross aslant {(road number, station): lean}."""
    out = {k: [] for k in main}
    walks = shapely.STRtree([LineString(r.line) for r in w.roads if r.cls in FOOT and not r.tunnel and not r.bridge and len(r.line) > 1])
    nodes = [f for f in w.features if f.cls == "crossing" and tree.geometries.size]
    for f in nodes:
        p = shapely.Point(f.x, f.y)
        for q in tree.query(p, predicate="dwithin", distance=2.0):
            k, kind, paint = main[q], f.tags.get("crossing", ""), f.tags.get("crossing:markings", "")
            if paint == "no" or not paint and kind in ("unmarked", "no"):
                style = ""
            elif paint in ("lines", "dashes", "dots") or not paint and kind == "traffic_signals":
                style = "lines"
            else:
                style = "zebra" if paint or kind else ""
            at = lines[k].project(p)
            if all(abs(at - o) > 3 for o, _ in out[k]):
                out[k].append((at, style))
    for f in w.roads:
        if f.subclass not in ("crosswalk", "cycle_crossing") or len(f.line) < 2:
            continue
        walk = LineString(f.line)
        for q in tree.query(walk, predicate="intersects"):
            k = main[q]
            at = lines[k].project(walk.intersection(lines[k]).centroid)
            if all(abs(at - o) > 5 for o, _ in out[k]):      # the walk is mapped, its paint is not
                out[k].append((at, "zebra" if RANK[w.roads[k].cls] >= 2 and f.subclass == "crosswalk" else ""))
    lean = {(k, at): _lean(lines[k], at, walks) for k in main for at, style in out[k] if style and len(walks.geometries)}
    return out, len(nodes) > 8, lean


def _others(w, main, k, lines, tree):
    """The carriageways that a road meets at an angle. Its crossings and stop lines end there, or they would run across the junction."""
    out = []
    for q in tree.query(lines[k], predicate="intersects"):
        o = main[q]
        if o == k:
            continue
        at = lines[k].intersection(lines[o]).centroid
        u, v = (np.array(g.interpolate(min(s + 4, g.length)).coords[0]) - np.array(g.interpolate(max(s - 4, 0)).coords[0]) for g in (lines[k], lines[o]) for s in (g.project(at),))
        if abs(u @ v) < 0.9 * np.hypot(*u) * np.hypot(*v):   # not the next piece of the same street
            out.append(strip(w.roads[o].line, 0, lines[o].length, 0, w.roads[o].width - 0.4))
    return unary_union([g for g in out if g.is_valid]) if out else EMPTY


def _longest(g):
    return max(shapely.get_parts(g), key=lambda p: p.area, default=EMPTY)


def markings(w: World, roadway) -> tuple[dict, list]:
    """Painted lines {"mark_white", "mark_yellow"} and crossings [(polygon, road angle)]."""
    main = [k for k, r in enumerate(w.roads) if r.cls in RANK and not r.tunnel and len(r.line) > 1]
    if not main:
        return {}, []
    yellow = yellow_centre(w)
    number = {id(w.roads[k]): k for k in main}
    blocked = {k: [] for k in main}
    left = {k: [] for k in main}                             # the same for the line on the left of one-way carriageways
    lines = {k: LineString(w.roads[k].line) for k in main}
    tree = shapely.STRtree([lines[k] for k in main])
    zebra, surveyed, lean = _crossings(w, main, lines, tree)
    white, painted = [], {"mark_white": [], "mark_yellow": []}
    tracks, busy = rail.spans(w), {k: [] for k in main}      # `busy`: junctions, where no stop line for a railroad has room
    for j in junctions.find(w):
        for arm in j.arms:
            k, r = number[id(arm.road)], arm.road
            if j.slip and r.subclass != "link":              # the lines of the street run past a turning lane
                continue
            edge = junctions.trim(arm, j)
            room = arm.free - edge
            over = sorted(tuple(sorted(((a - arm.at) * arm.way, (b - arm.at) * arm.way))) for a, b in tracks.get(id(r), ()))
            over = next((c for c in over if c[1] > 0), None)
            if over and over[0] > edge + 13:
                over = None                                  # room for a car between the tracks and the crossing
            busy[k].append(sorted((arm.at, arm.at + arm.way * (edge + 5))))
            own = [(at - arm.at) * arm.way for at, _ in zebra[k] if 0 < (at - arm.at) * arm.way < edge + 13]
            if not own and room > 12 and not (over and over[0] < edge + 5) and not arm.inner and r.cls in STREETS and not r.bridge \
                    and (j.signals and not surveyed or not surveyed and j.top >= 2 and RANK[r.cls] >= 2):
                own = [edge + 0.4 + ZEBRA / 2]
                zebra[k].append((arm.at + arm.way * own[0], "zebra"))
            shown = [d for d in own if any(abs(arm.at + arm.way * d - at) < 0.1 and style for at, style in zebra[k])]
            line_at = max(edge, max(shown) + ZEBRA / 2 + 1.0) if shown else edge
            slant = lean.get((k, min((at for at, _ in zebra[k]), key=lambda at: abs(arm.at + arm.way * max(shown) - at))), 0.0) if shown else 0.0
            plan = r.layout or lanes.Layout(*traffic_lanes(r)[:2], lane=(r.width - 2 * lanes.GUTTER) / max(1, sum(traffic_lanes(r)[:2])))
            if over and arm.inbound:                         # wait before the tracks, not on them
                line_at, slant = over[1] + rail.STOP - 0.4, 0.0
            stops = False
            if arm.inbound and line_at + 1 < arm.free and room > 8 and not (arm.inner and j.signals) and (stops := j.signals or arm.control not in ("", "wait") or shown) and not r.bridge:
                lo, hi = (plan.right, plan.divide[0]) if arm.way < 0 else (plan.divide[1], plan.divide[1] + plan.backward * plan.lane)
                a, b = sorted((arm.at + arm.way * line_at, arm.at + arm.way * (line_at + (0.4 if arm.control != "give_way" else 0.3))))
                bar = _band(r.line, a, b, lo + 0.125, hi - 0.125, slant) if slant else strip(r.line, a, b, (lo + hi) / 2, hi - lo - 0.25)
                bar = _longest(bar.difference(_others(w, main, k, lines, tree)))
                far = max(0.0, slant * lo * arm.way, slant * hi * arm.way)
                if arm.control == "give_way" and not j.signals:              # a broken line, as teeth
                    n = max(2, round((hi - lo) / 1.0))
                    bar = unary_union([strip(r.line, a, b, lo + (hi - lo) * (i + 0.5) / n, 0.55 * (hi - lo) / n) for i in range(n)])
                white.append(bar)
                if over:
                    busy[k].append(sorted((arm.at, arm.at + arm.way * (line_at + 1))))
                line_at += 0.4 + far
            if arm.inbound and arm.free - line_at > 9 and not r.bridge:
                white += _arrows(r, plan, arm, line_at)
            blocked[k].append(tuple(sorted((arm.at, arm.at + arm.way * line_at))))
            if r.oneway and (beside := junctions.left_of(arm, j)):      # streets on the right leave the median closed
                left[k].append(tuple(sorted((arm.at, arm.at + arm.way * (line_at if stops else junctions.trim(arm, j, beside))))))
    for r, at, way, (a, b) in rail.stops(w):                 # stop lines at railroads
        k = number.get(id(r))
        if k is None:
            continue
        blocked[k].append((a - rail.STOP, b + rail.STOP))
        left[k].append((a - 1.0, b + 1.0))
        if r.cls not in STREETS or any(lo - 0.5 < at < hi + 0.5 for lo, hi in busy[k]):
            continue
        plan = r.layout or lanes.Layout(*traffic_lanes(r)[:2], lane=(r.width - 2 * lanes.GUTTER) / max(1, sum(traffic_lanes(r)[:2])))
        lo, hi = (plan.right, plan.divide[0]) if way > 0 else (plan.divide[1], plan.divide[1] + plan.backward * plan.lane)
        white.append(strip(r.line, *sorted((at, at - way * 0.4)), (lo + hi) / 2, hi - lo - 0.25))
    bends = []
    for k, at, way, long, _, shift in tapers(w):             # only the line between the directions runs through
        a, b = sorted((at, at + way * long))
        if w.roads[k].bridge:
            continue
        blocked[k].append((a, b))
        if abs(shift) > 0.05 and w.roads[k].layout:
            s = np.linspace(a, b, 7)
            t = np.abs(s - at) / long
            by = _middle(w.roads[k]) + shift * (1 - t * t * (3 - 2 * t))
        else:
            s, by = np.array((a, b)), np.full(2, _middle(w.roads[k]))
        bends.append((k, s, by))

    crossings, w.zebras = [], []
    for k, spots in zebra.items():
        r = w.roads[k]
        length = stations(r.line)[-1]
        over = _others(w, main, k, lines, tree) if any(style for _, style in spots) else EMPTY
        for at, style in spots:
            if not style:
                continue
            slant = lean.get((k, at), 0.0)
            more = abs(slant) * r.width / 2
            blocked[k].append((at - ZEBRA / 2 - 1 - more, at + ZEBRA / 2 + 1 + more))
            left[k].append(blocked[k][-1])
            a, b = max(0.0, at - ZEBRA / 2), min(length, at + ZEBRA / 2)
            if b - a < 1.5:
                continue
            c = section(r.line, a, b)[[0, -1]]                # straight bars, also in a bend
            side = r.width / 2 - 0.25
            if style == "lines":
                long = stations(c)[-1]
                white += [_longest(_band(c, u, v, -side, side, slant).difference(over)) for u, v in ((0, 0.25), (long - 0.25, long))]
                continue
            if style == "zebra":
                w.zebras.append((k, at))
            crossings.append((_longest(_band(c, 0, stations(c)[-1], -side, side, slant).difference(over)).intersection(roadway),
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
    for k, seam, opposed in _dividers(w, main):
        lane = _lane_lines(w.roads[k], left[k], yellow, [(seam, False, "mark_yellow" if yellow and opposed else "mark_white")])
        across = [strip(w.roads[j].line, 0, lines[j].length, 0, w.roads[j].width) for j in (main[q] for q in tree.query(lines[k], predicate="dwithin", distance=12))
                  if j != k and _crosses(lines[k], lines[j])]
        across = unary_union([o for o in across if o.is_valid]) if across else EMPTY
        for colour, polys in lane.items():                   # no line through a junction, and no stubs beside it
            painted[colour] += [p for q in polys for p in shapely.get_parts(q.difference(across)) if p.length > 2 * min(8.0, 0.9 * lines[k].length)]
    for k, s, by in bends:
        r = w.roads[k]
        if r.oneway or RANK[r.cls] < 2 or r.layout and not r.layout.painted:
            continue
        free = [b for b in blocked[k] if not (abs(b[0] - s[0]) < 1e-6 and abs(b[1] - s[-1]) < 1e-6)]
        pair = [((s, by + d), False, "mark_yellow") for d in (-0.12, 0.12)] if yellow else [((s, by), False, "mark_white")]
        for colour, polys in _lane_lines(r, free, yellow, pair).items():
            painted[colour] += polys
    inside = roadway.buffer(-0.12)
    painted["mark_white"] += white
    return {c: unary_union(v).intersection(inside) for c, v in painted.items() if v}, crossings


def _crosses(line, other) -> bool:
    """Whether another road runs across this one, not along it."""
    at = line.project(shapely.shortest_line(line, other).interpolate(0))
    if line.intersects(other):
        at = line.project(line.intersection(other).representative_point())
    p = line.interpolate(at)
    u, v = (np.subtract(g.interpolate(min(g.length, s + 6.0)).coords[0], g.interpolate(max(0.0, s - 6.0)).coords[0]) for g, s in ((line, at), (other, other.project(p))))
    return abs(u @ v) < 0.6 * np.hypot(*u) * np.hypot(*v)


def _dividers(w: World, main):
    """Left edge line of one-way carriageways: [(road, (stations, offset at each), whether the traffic beyond comes towards it)].

    Halves of a street that touch thereby get the usual double line between them, from the point where they part.
    Beside a carriageway of the same direction, such as a turn lane drawn as a road of its own, it is a lane line.
    """
    own = [k for k in main if w.roads[k].oneway and not w.roads[k].bridge]
    lines = [LineString(w.roads[k].line) for k in own]
    tree = shapely.STRtree(lines)
    out, widened = [], {}
    for k, at, way, long, wide, _ in tapers(w):
        widened.setdefault(k, []).append((at, long, wide))
    for k, line in zip(own, lines):
        r = w.roads[k]
        at = np.linspace(0, line.length, max(2, round(line.length / 3)) + 1)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        half = np.full(len(p), r.width / 2)
        for a, long, wide in widened.get(k, ()):
            u = np.minimum(np.abs(at - a) / long, 1.0)
            half = np.maximum(half, (wide + (r.width - wide) * u * u * (3 - 2 * u)) / 2)
        gap, lane, other = (np.full(len(p), np.nan) for _ in range(3))
        between = np.zeros(len(p), bool)                     # the next lane on the left goes the same way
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
            turn = (t * way).sum(1) / np.maximum(np.hypot(*way.T), 1e-9)
            beside = along < 0.3 * np.maximum(left, 0) + 0.5
            share = left * r.width / (r.width + o.width)     # touching halves share the space
            ok = (turn < np.where(left < 8, -0.6, -0.8)) & (left > -0.05) & (beside | (left < 8) & (along < left + 0.5))
            new = np.minimum(share - 0.12, half - 0.2)
            if o.name == r.name:                             # its own other half counts, not a street that joins there
                gap = np.where(ok, np.fmin(gap, new), gap)
            else:
                other = np.where(ok, np.fmin(other, new), other)
            apart = (r.width + o.width) / 2
            same = (turn > 0.8) & (left > 0.5) & (left < apart + 1.0) & beside
            between |= same
            lane = np.where(same & (left > 0.6 * apart), np.fmin(lane, np.minimum(share, r.width / 2)), lane)
        gap = np.where(np.isnan(gap), other, gap)
        if (~np.isnan(gap)).sum() > 2:                       # the edge goes on where the halves draw apart
            gap = np.where(np.isnan(gap), half - 0.2, gap)
        gap[between] = np.nan
        for seam, opposed in ((gap, True), (lane, False)):
            for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(np.isnan(seam))) + 1):
                if len(run) > 2 and not np.isnan(seam[run[0]]):
                    out.append((k, (at[run], seam[run], np.zeros(len(run))), opposed))
    within = {id(a.road) for j in junctions.find(w) for a in j.arms if a.inner and a.gap > 0.8 * stations(a.road.line)[-1]}
    out = [s for s in out if id(w.roads[s[0]]) not in within]        # nothing in the middle of a crossing
    _join(w, out)
    return out


def _join(w: World, seams, reach=2.0) -> None:
    """Let the line of one road end where that of the next begins, as where a turn lane leaves a carriageway."""
    def end(k, seam, last):
        line, i = LineString(w.roads[k].line), -1 if last else 0
        if abs(seam[0][i] - (line.length if last else 0.0)) > 0.01:
            return None
        p, q = (np.array(line.interpolate(s).coords[0]) for s in ((line.length - 0.5, line.length) if last else (0.0, 0.5)))
        t = (q - p) / max(np.hypot(*(q - p)), 1e-9)
        n = np.array((-t[1], t[0]))
        return (q if last else p), t, n, (q if last else p) + n * seam[1][i]

    lines = [(k, seam) for k, seam, opposed in seams if opposed]
    starts = [(k, seam, got) for k, seam in lines if (got := end(k, seam, False))]
    pairs = []
    for i, (k, seam) in enumerate(lines):
        here = end(k, seam, True)
        for j, (m, other, there) in enumerate(starts):
            if here and m != k and np.hypot(*(there[0] - here[0])) < 0.5 and there[1] @ here[1] > 0.8:
                pairs.append((float(np.hypot(*(there[3] - here[3]))), i, j, here))
    ended, begun = set(), set()
    for far, i, j, here in sorted(pairs, key=lambda x: x[:3]):       # the closest first, and each only once
        if far > reach or i in ended or j in begun:
            continue
        ended.add(i)
        begun.add(j)
        there = starts[j][2]
        meet = (here[3] + there[3]) / 2
        for (p, t, n, _), (_, by, along), at in ((here, lines[i][1], -1), (there, starts[j][1], 0)):
            by[at], along[at] = n @ (meet - p), t @ (meet - p)


def _arrows(r: Road, plan, arm, line_at):
    """Turn arrows on the lanes of an arm, near the stop line and once more further back."""
    turns = plan.turns[0 if arm.way < 0 else 1]
    if not any(turns) or not plan.painted:
        return []
    out, line = [], LineString(r.line)
    start = plan.divide[0] if arm.way < 0 else plan.divide[1]
    for back in (4.0, 26.0):
        far = line_at + back + 5.0
        if far > arm.free - 1:
            break
        tail, head = (np.array(line.interpolate(arm.at + arm.way * d).coords[0]) for d in (far, far - 5.0))
        u = (head - tail) / max(np.hypot(*(head - tail)), 1e-6)
        v = np.array((-u[1], u[0]))
        for i, t in enumerate(turns):
            shape = _arrow(t)
            if shape is None:
                continue
            across = start - (i + 0.5) * plan.lane if arm.way < 0 else -(start + (i + 0.5) * plan.lane)
            across = across if plan.backward or arm.way > 0 else plan.right + (plan.forward - i - 0.5) * plan.lane
            out.append(shapely.transform(shape, lambda c: tail + c[:, :1] * u + (c[:, 1:2] + across) * v))
    return out


def traffic_lanes(r: Road) -> tuple[int, int]:
    """Lanes along and against a road without a layout, from its width."""
    n = min(4, max(1, int(((r.width if r.oneway else r.width / 2) + 0.4) / LANE_WIDTH)))
    return n, 0 if r.oneway else n


LANE_WIDTH = 4.0            # narrowest lane the game knows, see traffic.NARROW_LANE


def lane_plan(r: Road, yellow: bool):
    """Lines of a road as (offset to the left, dashed, colour)."""
    rank, hw = RANK.get(r.cls, 0), r.width / 2
    centre = "mark_yellow" if yellow else "mark_white"
    f, b = traffic_lanes(r)
    p = r.layout or lanes.Layout(f, b, lane=(r.width - 2 * lanes.GUTTER) / (f + b))
    if not p.painted or rank < 2 and p.forward + p.backward < 3 and not any(p.cycle):
        return []
    out, (left, right) = [], p.divide
    for start, n, turns, way in ((left, p.forward, p.turns[0], -1), (right, p.backward, p.turns[1], 1)):
        own = [bool(t) and "through" not in t for t in turns] or [False] * n
        out += [(start + way * i * p.lane, not (own[i - 1] or own[i]), "mark_white") for i in range(1, n)]      # solid beside turn lanes
    if p.backward and p.centre:                              # a shared turn lane: solid outside, broken inside
        for at, way in ((left, 1), (right, -1)):
            out += [(at, False, centre), (at + way * 0.24, True, centre)]
    elif p.backward and yellow:
        out += [(left - 0.12, False, centre), (left + 0.12, False, centre)]
    elif p.backward:
        out.append((left, p.forward + p.backward == 2 and rank < 5, centre))
    last = right + p.backward * p.lane if p.backward else left
    for at, side, bike, way in ((p.right, p.side[1], p.cycle[1], -1), (last, p.side[0], p.cycle[0], 1)):
        if bike or rank >= 5 or p.backward == 0 and rank >= 4 and way < 0:
            out.append((at, False, "mark_white"))
        if bike and side - bike > 0.5:
            out.append((at + way * bike, False, "mark_white"))
    return [q for q in out if abs(q[0]) < hw - 0.15]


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
                at, by, *along = shift
                a, b = max(a, at[0]), min(b, at[-1])
                if b - a > 2:
                    s = np.concatenate(([a], at[(at > a + 0.1) & (at < b - 0.1)], [b]))
                    ahead = np.interp(s, at, along[0]) if along else np.zeros(len(s))
                    line = LineString(r.line)
                    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
                    t = np.gradient(p, axis=0)
                    n = np.column_stack((-t[:, 1], t[:, 0])) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
                    out[colour].append(LineString(p + n * np.interp(s, at, by)[:, None] + t / np.maximum(np.hypot(*t.T), 1e-9)[:, None] * ahead[:, None]).buffer(0.065, cap_style="flat", join_style="mitre"))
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


def parking(w: World, roadway, blocked, walks=EMPTY):
    """(asphalt lots, marked bays, planted islands) of the mapped car parks. Bays follow the mapped aisles and keep clear of `walks`."""
    lots = unary_union([a.poly for a in w.areas if a.cls == "parking"])
    aisles = sorted((r for r in w.roads if _aisle(r) and not r.bridge and not r.tunnel), key=lambda r: -stations(r.line)[-1])
    paved = unary_union([lots] + [_corridor(r, AISLE - r.width / 2) for r in aisles])
    paved = paved.buffer(2).buffer(-2)
    try:
        paved = paved.difference(roadway).difference(blocked)
    except shapely.errors.GEOSException:                     # nearly touching outlines, as in Hong Kong: millimetres decide
        flat = lambda g: shapely.union_all([p for p in shapely.get_parts(shapely.get_parts(shapely.make_valid(g))) if p.geom_type == "Polygon"], grid_size=0.001)
        paved = shapely.difference(flat(paved), shapely.union(flat(roadway), flat(blocked), grid_size=0.001), grid_size=0.001)
    free = unary_union([lots, *[LineString(r.line).buffer(AISLE, cap_style="flat") for r in aisles]]).intersection(paved)
    free = free.difference(walks.buffer(0.6, quad_segs=2))
    rows = []
    for r in aisles + [r for r in w.roads if r.tags.get("bays") and not _aisle(r)]:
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
