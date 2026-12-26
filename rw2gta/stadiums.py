"""Running tracks with everything around them: lanes, the field inside, stands, a fence with a gate, masts and a board.

The map data mostly knows no more than the outline of the track and one sport. The rest comes, in this order, from the map, from the open
laser scans of the USA (stands are strips that rise away from the track), from the aerial photo (colour of the track, artificial turf) and
only then from custom: schools in the USA and Canada play American football and soccer on the same field and have a large stand on the
side of the school and a small one opposite. Elsewhere nothing is invented but the lanes.
"""
from __future__ import annotations

import dataclasses
import math
import struct
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import lidar, sports
from .sports import Field
from .world import Building, World

RUNNING = {"", "athletics", "running", "track", "track_and_field", "multi"}
SCHOOL = {"school", "college", "university", "education"}
LANE = 1.22
REACH = 32.0                 # how far from the track a stand may lie
MOST = 16                    # tracks of one map that get a laser scan
ROW = 0.76


@dataclasses.dataclass
class Stand:
    """Bleachers: metres above the ground at the front walk and at the last row, and the direction to the field."""
    front: float
    back: float
    way: tuple[float, float]
    box: bool = False        # with a room for the press on top


@dataclasses.dataclass
class Venue:
    outline: Polygon                                         # outer edge of the track
    inner: Polygon                                           # what lies inside the lanes
    paint: dict = dataclasses.field(default_factory=dict)    # material: area, first ones on top
    gear: list = dataclasses.field(default_factory=list)     # for `sports.build`
    fences: list = dataclasses.field(default_factory=list)   # for `gardens.build`
    lined: bool = False                                      # the lines of the field are in `paint`


def gap(a, b) -> float:
    """Distance, which to nothing at all is endless."""
    return math.inf if a.is_empty or b.is_empty else a.distance(b)


def oval(poly: Polygon):
    """(outer edge, inside of the lanes) of a running track, None if the shape is not one."""
    outline = Polygon(poly.exterior)
    f = Field(outline)
    if not (95 < f.long < 230 and 40 < f.wide < 140 and f.long > 1.15 * f.wide and f.full > 0.8):
        return None
    hole = max((Polygon(r) for r in poly.interiors), key=lambda p: p.area, default=None)
    if hole is None or hole.area < 0.4 * outline.area:       # mapped as one filled shape
        hole = outline.buffer(-8 * LANE)
    return (outline, hole) if hole.geom_type == "Polygon" and hole.area > 1500 else None


# ---------------------------------------------------------------- what the photo and the laser saw

def seen(w: World, photo, area, green=False) -> np.ndarray | None:
    """Median colour of an area in the photo of the whole map, on request of its green parts only; black parts did not come."""
    if photo is None or area.is_empty:
        return None
    x0, y0, x1, y1 = area.bounds
    x, y = np.meshgrid(np.arange(x0, x1, 1.5), np.arange(y0, y1, 1.5))
    ok = shapely.contains_xy(area, x, y)
    h, wide = photo.shape[:2]
    i = ((w.y1 - y[ok]) / (w.y1 - w.y0) * h).astype(int).clip(0, h - 1)
    j = ((x[ok] - w.x0) / (w.x1 - w.x0) * wide).astype(int).clip(0, wide - 1)
    c = photo[i, j].astype(float)
    c, n = c[c.sum(1) > 30], ok.sum()
    if green:                                                # sunny lawn: no tarmac, no crowns of trees
        c, n = c[(c[:, 1] > c[:, 0]) & (c[:, 1] > c[:, 2] + 6)], 0
        c = c[c.sum(1) >= np.median(c.sum(1))] if len(c) else c
    return np.median(c, 0) if len(c) > 60 and len(c) > 0.5 * n else None


def _coat(tone) -> str:
    """Material of the lanes."""
    if tone is None:
        return "track_red"
    r, g, b = tone
    return "track_blue" if b > r + 12 else "track_red" if r > g + 14 else "track_grey"


def _is_turf(tone, lawn) -> bool:
    """Artificial grass is a cool green, a lawn in the same photo has far less blue than red."""
    return tone is not None and lawn is not None and tone[1] >= max(tone[0], tone[2]) and (tone[2] - tone[0]) - (lawn[2] - lawn[0]) > 11


def scan(w: World, area, cache: Path) -> np.ndarray | None:
    """Laser points (x, y, z, class, last return) around an area, z in metres. None where there is no scan."""
    from .world import M_LAT, _tile
    if lidar.lazrs is None:
        return None
    x0, y0, x1, y1 = area.bounds
    box = w.lon0 + x0 / w.kx, w.lat0 + y0 / M_LAT, w.lon0 + x1 / w.kx, w.lat0 + y1 / M_LAT
    names = lidar.scans(box)
    if not names:
        return None
    store = cache / ("track_" + "_".join(f"{v:.5f}" for v in box) + ".npy")
    middle = np.array(((x0 + x1) / 2, (y0 + y1) / 2, 0, 0, 0))              # other maps of this place have another origin
    if store.is_file():
        p = np.load(store).astype(float)
        return p + middle if len(p) else None
    lo, hi, scale = lidar._mercator(*box[:2]), lidar._mercator(*box[2:]), math.cos(math.radians(w.lat0))
    p = np.zeros((0, 5))
    for name in names[:3]:
        p = lidar.fetch(name, np.array(lo), np.array(hi), scale)
        if len(p) > 1.0 * (x1 - x0) * (y1 - y0):
            break
        p = p[:0]
    if len(p):
        lon, lat = np.degrees(p[:, 0] / lidar.EARTH), np.degrees(2 * np.arctan(np.exp(p[:, 1] / lidar.EARTH)) - math.pi / 2)
        p[:, 0], p[:, 1] = (lon - w.lon0) * w.kx, (lat - w.lat0) * M_LAT
        # some scans count in feet and do not say so: the elevation above the sea tells
        n = 2 ** 14
        tx, ty = ((box[0] + box[2]) / 2 + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians((box[1] + box[3]) / 2))) / math.pi) / 2 * n
        level = float(np.median(_tile(14, int(tx), int(ty), cache, set())[int(ty % 1 * 255)][max(0, int(tx % 1 * 256) - 4):int(tx % 1 * 256) + 5]))
        ground = p[p[:, 3] == 2]
        if level > 12 and len(ground) and np.median(ground[:, 2]) > 2.1 * level:
            p[:, 2] *= lidar.FEET
    np.save(store, (p - middle).astype(np.float32))
    return p if len(p) else None


def find_stands(p: np.ndarray, f: Field, taken=None) -> list[tuple[Polygon, Stand]]:
    """Stands along both long sides of a field in laser points: strips that rise evenly away from it."""
    out = []
    uv = (p[:, :2] - f.mid) @ np.column_stack((f.u, f.v))
    for side in (-1, 1):
        d = side * uv[:, 1] - f.wide / 2
        k = (np.abs(uv[:, 0]) < f.long / 2) & (d > -3) & (d < REACH)
        ground = p[k & (p[:, 3] == 2), 2]
        solid = k & ~np.isin(p[:, 3], (2, 3, 4, 5, 7, 9, 18))
        if len(ground) < 50 or solid.sum() < 60:
            continue
        s, t, h = uv[solid, 0], d[solid], p[solid, 2] - np.percentile(ground, 40)
        if taken is not None:
            free = ~shapely.contains_xy(taken, p[solid, 0], p[solid, 1])
            s, t, h = s[free], t[free], h[free]
        n, m = int(f.long / 2) + 1, int(REACH) + 4           # squares of 2 by 1 metres
        grid, i, j = np.full((n, m), np.nan), ((s + f.long / 2) / 2).astype(int).clip(0, n - 1), (t + 3).astype(int).clip(0, m - 1)
        order = np.lexsort((h, i * m + j))
        key = (i * m + j)[order]
        first = np.flatnonzero(np.diff(key, prepend=-1))
        count = np.diff(np.append(first, len(key)))
        grid.ravel()[key[first]] = np.where(count > 1, h[order][first + count // 2], np.nan)
        found = {}
        for a in range(n):                                   # one cut across the stand after the other
            on = np.flatnonzero((grid[a] > 0.35) & (grid[a] < 16))
            runs = np.split(on, np.flatnonzero(np.diff(on) > 2) + 1)
            for r in runs:
                if len(r) < 4 or grid[a, r[0]] > 3.2:
                    continue
                z = grid[a, r]
                rise, base = np.polyfit(r, z, 1)
                if z[-1] > z.max() - 0.6 and 0.16 < rise < 0.9 and np.median(np.abs(z - rise * r - base)) < 0.35:
                    found[a] = r[0] - 3, r[-1] - 2, float(rise * r[0] + base), float(rise * r[-1] + base)
                    break
        runs = np.split(np.array(sorted(found), int), np.flatnonzero(np.diff(sorted(found)) > 2) + 1)
        whole = []
        for r in runs:                                       # a room for the press in the middle does not cut a stand in two
            if whole and len(r) > 2 and len(whole[-1]) > 2 and r[0] - whole[-1][-1] < 10:
                a, b = (np.median([found[i] for i in q], 0) for q in (whole[-1], r))
                between = grid[whole[-1][-1] + 1:r[0], int(max(a[0], b[0])) + 3:int(min(a[1], b[1])) + 3]
                if np.abs(a - b).max() < 1.6 and between.size and (between > 0.8).mean() > 0.6:
                    whole[-1] = np.concatenate((whole[-1], r))
                    continue
            whole.append(r)
        for r in whole:
            if len(r) < 5:
                continue
            d0, d1, low, high = np.median([found[a] for a in r], 0)
            s0, s1 = r[0] * 2 - f.long / 2, r[-1] * 2 + 2 - f.long / 2
            if d1 - d0 < 3 or high - low < 0.8:
                continue
            way = -side * f.v
            out.append((f.rect(s0, side * (f.wide / 2 + d0), s1, side * (f.wide / 2 + d1)), Stand(max(float(low) - 0.3, 0.3), float(high), (float(way[0]), float(way[1])))))
    return out


# ---------------------------------------------------------------- what is usual

def usual_stands(f: Field, home, blocked) -> list[tuple[Polygon, Stand]]:
    """A large stand on the side of the school and a small one opposite, moved and shortened until they stand free."""
    out, near = [], 1 if (np.asarray(home) - f.mid) @ f.v > 0 else -1
    for side, long, deep, back in ((near, 56.0, 11.5, 5.6), (-near, 36.0, 6.0, 2.9)):
        way = -side * f.v
        for share, off in ((s, g) for s in (1.0, 0.7, 0.45) for g in (2.5, 5.0, 9.0)):
            a = min(long, 0.62 * f.long) * share / 2
            q = f.rect(-a, side * (f.wide / 2 + off), a, side * (f.wide / 2 + off + deep))
            if gap(blocked, q) > 0.8:
                out.append((q, Stand(1.1, back, (float(way[0]), float(way[1])))))
                break
    return out


def _fence(w: World, v: Venue, stands, goal, solid, ways) -> None:
    """A wire fence around track and stands with one gate, on the side of the school."""
    around = unary_union([v.outline.buffer(3.5), *(q.buffer(2.0, join_style="mitre") for q in stands)]).buffer(8).buffer(-7).simplify(0.4)
    if around.geom_type != "Polygon":
        return
    ring = around.exterior
    line = ring.difference(unary_union([solid.buffer(0.7), ways]))
    mapped = [b[0] for b in w.barriers if b[1] in ("fence", "wall") and b[0].distance(ring) < 5]
    if mapped:                                               # that one is built where it really is
        line = line.difference(unary_union(mapped).buffer(5))
    spots = [ring.interpolate(s) for s in np.arange(0, ring.length, 4.0)]
    spots = [q for q in spots if line.distance(q) < 0.1 and all(q.distance(s) > 6 for s in stands) and gap(solid, q) > 4]
    if spots:
        at = min(spots, key=goal.distance)
        s = ring.project(at)
        a, b = ring.interpolate((s - 1) % ring.length), ring.interpolate((s + 1) % ring.length)
        along = np.array((b.x - a.x, b.y - a.y))
        along /= max(np.hypot(*along), 1e-6)
        out = np.array((along[1], -along[0]))
        if around.contains(Point(np.array((at.x, at.y)) + out)):
            out = -out
        line = line.difference(at.buffer(2.6))
        v.gear.append(("gate", np.array((at.x, at.y)), out))
    line = shapely.line_merge(line) if line.geom_type == "MultiLineString" else line
    v.fences = [(q, "chain", "", 1.8) for q in shapely.get_parts(line) if q.geom_type == "LineString" and q.length > 1.5]


def _lanes(v: Venue, f: Field, home: int) -> None:
    """White lines between the lanes and the finish at the end of the home straight."""
    ring, start = v.outline.difference(v.inner), v.inner
    wide = 2 * ring.area / (v.outline.length + v.inner.length)
    if Field(v.inner).full > 0.93:                           # a rectangle: the ends are paved as well, the lanes run round outside of them
        lap = v.outline.buffer(-18).buffer(18, quad_segs=16)            # without the start of the sprint
        wide = float(np.clip(min(q.distance(lap.exterior) for q in map(Point, (f.at(0, s * Field(v.inner).wide / 2) + Field(v.inner).mid - f.mid for s in (-1, 1)))), 4 * LANE, 8 * LANE))
        start = lap.buffer(-wide)
    n = int(np.clip(round(wide / LANE), 3, 8))
    lines = [start.buffer(wide / n * k if k else 0.06, quad_segs=6).simplify(0.06).exterior.buffer(0.035, quad_segs=1, cap_style="flat", join_style="mitre") for k in range(n)]
    end = (f.long - f.wide) / 2
    lines.append(f.shape(LineString(((end, 0), (end, home * f.wide)))).buffer(0.12, cap_style="flat"))
    v.paint["chalk"] = unary_union(lines).intersection(ring.buffer(-0.01))


def find(w: World, cache: Path, photo=None) -> None:
    """Fill `w.venues` and add their stands to the buildings."""
    w.venues = []
    ovals = []
    for a in w.areas:
        if a.cls == "track" and a.sport.split(";")[0].strip() in RUNNING and a.poly.distance(w.extent.exterior) > 1 and (got := oval(a.poly)):
            if not any(got[0].intersection(v[0]).area > 0.3 * got[0].area for v in ovals):
                ovals.append((*got, a))
    if not ovals:
        return
    usa = sports.north_american(w)
    schools = [a.poly for a in w.areas if a.cls in SCHOOL]
    solid = shapely.STRtree([b.poly for b in w.buildings]) if w.buildings else None
    streets = [LineString(r.line).buffer(r.width / 2 + (1.2 if r.drivable else 0.8), cap_style="flat") for r in w.roads if len(r.line) > 1 and not r.tunnel]
    streets = shapely.STRtree(streets)
    for number, (outline, inner, area) in enumerate(ovals):
        v, f = Venue(outline, inner), Field(outline)
        around = outline.buffer(REACH + 14)
        near = [w.buildings[i] for i in solid.query(around, predicate="intersects")] if solid is not None else []
        school = [s for s in schools if s.distance(outline) < 60]
        for b in near:                                       # kiosks, sheds and changing rooms, not houses with a back yard
            if b.kind == "house" and not b.known and (b.poly.distance(outline) < 12 or usa and school and b.poly.distance(outline) < 25):
                b.kind, b.floors = "civic", 1 if b.height < 5.5 else b.floors
        own = [b for b in near if b.cls in ("grandstand", "stadium", "bleachers") and b.poly.distance(outline) < REACH]
        taken = unary_union([b.poly for b in near]) if near else Polygon()
        ways = [streets.geometries[i] for i in streets.query(around, predicate="intersects")]
        ways = unary_union(ways).difference(outline.buffer(0.5)) if ways else Polygon()
        flat = unary_union([a.poly for a in w.areas if a is not area and a.cls in ("parking", "pitch", "playground") and a.poly.intersects(around) and not inner.buffer(3).contains(a.poly)] or [Polygon()])
        halls = [b for b in w.buildings if b.poly.area > 900 and b.poly.distance(outline) < 260 and any(s.intersects(b.poly) for s in school)]
        goal = max(halls, key=lambda b: b.poly.area).poly if halls else None
        fields = [a for a in w.areas if a.cls == "pitch" and inner.buffer(4).contains(a.poly) and a.poly.area > 0.3 * inner.area]
        played = {s.strip() for a in fields for s in a.sport.split(";")} - {""}

        stands, p = [], None
        if usa or own:
            if number < MOST:
                try:
                    p = scan(w, outline.buffer(REACH + 4), cache)
                except (OSError, ValueError, KeyError, struct.error, lidar.lazrs.LazrsError) as error:       # a nice extra, never a reason to fail
                    print("no laser scan of the track:", error)
            if p is not None:
                stands = []
                for q, s in find_stands(p, f):
                    on = [b for b in near if b.poly.intersection(q).area > 0.5 * min(b.poly.area, q.area) and b.poly.area < 2.2 * q.area]
                    for b in on:                             # in the map as a building of some kind
                        b.cls, b.stand, b.height, b.height_known, b.kind = "grandstand", s, s.back, True, "industrial"
                        own += [b] if b not in own else []
                    if not on and q.intersection(taken).area < 0.25 * q.area:
                        stands.append((q, s))
                stands = [(q, s) for q, s in stands if q.intersection(ways).area < 0.1 * q.area]
            elif usa and not own and (school or played & {"american_football", "football"}):
                centre = goal.centroid if goal is not None else school[0].centroid if school else outline.centroid
                stands = usual_stands(f, (centre.x, centre.y), unary_union([taken, ways, flat, w.water]))
        if usa and school:
            for b in own:                                    # schools have plain bleachers, not a roof over concrete steps
                if b.stand is None:
                    c = b.poly.centroid
                    way = f.v * (-1 if (np.array((c.x, c.y)) - f.mid) @ f.v > 0 else 1)
                    b.stand = Stand(1.1, float(np.clip(b.height if b.height_known else 0.45 * side_wide(f, b.poly) + 1, 2.4, 0.5 * side_wide(f, b.poly) + 1.6)), (float(way[0]), float(way[1])))
        every = stands + [(b.poly, b.stand) for b in own if b.stand]
        if every:
            big = max(every, key=lambda q: q[0].area)
            big[1].box = usa and big[1].back > 4 and big[0].area > 350
        for n, (q, s) in enumerate(stands):
            c = q.centroid
            w.buildings.append(Building(f"stand:{round(c.x + w.lon0 * w.kx)}:{round(c.y + w.lat0 * 111_320)}", q, s.back, 1, "industrial", True, cls="grandstand", known=True, stand=s))
        feet = [q for q, _ in stands] + [b.poly for b in own]
        main = max(feet, key=lambda q: q.area).centroid if feet else goal.centroid if goal is not None else None
        home = 1 if main is None or (np.array((main.x, main.y)) - f.mid) @ f.v > 0 else -1

        # the field inside
        tone, lawn = seen(w, photo, inner.buffer(-6)), None
        if tone is not None:
            grass = around.difference(unary_union([outline.buffer(6), taken.buffer(3), ways.buffer(3), flat, *(q.buffer(2) for q in feet)]))
            lawn = seen(w, photo, grass, True)
        surfaces = {a.surface for a in fields}
        made = bool(surfaces & {"artificial_turf", "artificial", "turf"})
        football = "american_football" in played or usa and (bool(school) and bool(fields) and played <= {"soccer", "football", "american_football", "multi", "lacrosse", "field_hockey"} or "football" in played)
        if tone is not None and lawn is not None and not made and not surfaces & {"grass"}:
            made = _is_turf(tone, lawn)
        elif football and not surfaces - {""} and bool(feet) and tone is None:
            made = True                                      # as at most schools with stands by now
        _lanes(v, f, home)
        if football:
            g = Field(inner)
            g.v, g.u = (f.v, f.u)                            # so that numbers and the gate agree about left and right
            soccer = bool(played & {"soccer", "multi"}) or bool(school)
            marks, gear = sports.field_marks(g, ("american_football", "soccer") if soccer else ("american_football",))
            if gear:
                for m, shape in marks.items():
                    if m != "turf_dark" or made:
                        shape = shape.intersection(inner.buffer(-0.4))
                        v.paint[m] = v.paint[m].union(shape) if m in v.paint else shape
                v.gear += gear
                v.lined = True
        coat = {"asphalt": "track_grey", "concrete": "track_grey", "dirt": "dirt", "ground": "dirt", "gravel": "gravel", "fine_gravel": "gravel", "compacted": "gravel", "sand": "sand",
                "grass": None}.get(area.surface, _coat(seen(w, photo, outline.difference(inner).buffer(-1.5))))
        if coat in ("dirt", "gravel", "sand", None):
            v.paint.pop("chalk", None) if not v.lined else None
        if coat:
            v.paint[coat] = outline.difference(inner)
        if made:
            v.paint["turf"] = inner if football else unary_union([a.poly for a in fields])

        # what stands around it
        if usa and (feet or school):
            blocked = unary_union([taken, flat])
            target = goal or (flat if not flat.is_empty else school[0] if school else outline)
            _fence(w, v, feet, target, blocked, ways)
        if feet and (usa or len(feet) > 1):
            for s in (-1, 1):                                # four masts, behind the stands
                back = max([side_depth(f, q) for q in feet if np.sign((np.array(q.centroid.coords[0]) - f.mid) @ f.v) == s] or [4.0])
                for u in (-0.23 * f.long, 0.23 * f.long):
                    at = f.at(u, s * (f.wide / 2 + back + 1.8))
                    if gap(unary_union([taken, ways, *feet]), Point(at)) > 0.6:
                        v.gear.append(("mast", at, -s * f.v))
            if usa:
                for s in (-1, 1):
                    at = f.at(s * (f.long / 2 + 5), 0)
                    if gap(unary_union([taken, ways, flat]), Point(at)) > 6:
                        v.gear.append(("board", at, -s * f.u))
                        break
        w.venues.append(v)


def side_wide(f: Field, q: Polygon) -> float:
    return float(np.ptp((shapely.get_coordinates(q) - f.mid) @ f.v))


def side_depth(f: Field, q: Polygon) -> float:
    """How far a shape reaches from the long side of a field."""
    return float(np.abs((shapely.get_coordinates(q) - f.mid) @ f.v).max() - f.wide / 2)
