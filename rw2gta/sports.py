"""Sports fields and playgrounds: surfaces, painted lines, and the goals, nets and swings that stand on them.

The map data has the outline of a field and often the sport. Lines follow the rules of the game, shrunk where the
field is smaller than that.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from .shapes import Frame, Sink
from .world import World

LINE = 0.12
GRASSY = {"soccer", "football", "american_football", "rugby", "rugby_union", "rugby_league", "field_hockey", "lacrosse", "multi", "gaelic_games"}
COURTS = {"tennis", "basketball", "netball", "volleyball", "pickleball", "badminton", "handball", "futsal", "padel", "streetball"}
STEEL = "METAL_SOLID_MEDIUM"


class Field:
    """A rectangle in the plane: u runs along the long side, v across, both from the middle, in metres."""

    def __init__(self, poly: Polygon):
        c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(poly))[:4]
        a, b = c[1] - c[0], c[2] - c[1]
        if np.hypot(*a) < np.hypot(*b):
            a, b = b, a
        self.mid = c.mean(0)
        self.long, self.wide = float(np.hypot(*a)), float(np.hypot(*b))
        self.u, self.v = a / self.long, np.array((-a[1], a[0])) / self.long
        self.full = poly.area / (self.long * self.wide)

    def at(self, u, v):
        return self.mid + self.u * u + self.v * v

    def shape(self, g):
        return shapely.transform(g, lambda c: self.mid + c[:, :1] * self.u + c[:, 1:] * self.v)

    def rect(self, u0, v0, u1, v1):
        return self.shape(box(u0, v0, u1, v1))


def north_american(w: World) -> bool:
    lon, lat = w.lon0, w.lat0
    return w.country in ("US", "CA") if getattr(w, "country", "") else -168 < lon < -52 and lat > 49 or -125 < lon < -66.9 and 24.4 < lat < 49


def _lines(*parts):
    """Painted lines from outlines and polylines in field coordinates."""
    return unary_union([shapely.buffer(p.boundary if p.geom_type == "Polygon" else p, LINE / 2, cap_style="square", quad_segs=2) for p in parts])


def _soccer(f: Field, half=None):
    a, b = half or min(f.long / 2 - 1.5, 52.5), min(f.wide / 2 - 1.5, 34.0)
    k = min(a / 52.5, b / 34.0)
    parts = [box(-a, -b, a, b), LineString(((0, -b), (0, b))), Point(0, 0).buffer(9.15 * k, quad_segs=8)]
    for s in (-1, 1):
        for deep, half in ((16.5 * k, 20.15 * k), (5.5 * k, 9.16 * k)):
            parts.append(LineString(((s * a, -half), (s * (a - deep), -half), (s * (a - deep), half), (s * a, half))))
    return _lines(*parts), a


DIGITS = {"0": ((0, 0), (1, 0), (1, 2), (0, 2), (0, 0)), "1": ((0.5, 0), (0.5, 2), (0.15, 1.7)), "2": ((1, 0), (0, 0), (0, 1), (1, 1), (1, 2), (0, 2)),
          "3": ((0, 0), (1, 0), (1, 2), (0, 2)), "4": ((0.9, 0), (0.9, 2), (0, 0.7), (1.1, 0.7)), "5": ((0, 0), (1, 0), (1, 1.1), (0, 1.1), (0, 2), (1, 2))}


def _american(f: Field):
    """Lines of an American football field, 120 by 53 1/3 yards, and its end zones. None if there is no room for one."""
    yard = min(0.9144, (f.long - 0.5) / 120, (f.wide - 0.5) / 53.34)
    if yard < 0.78:
        return None
    a, b = 60 * yard, 26.67 * yard
    lines = [box(-a, -b, a, b), *(LineString(((x * 5 * yard, -b), (x * 5 * yard, b))) for x in range(-10, 11))]
    thin = [LineString(((x * yard, s * h - 0.3), (x * yard, s * h + 0.3))) for x in range(-49, 50) if x % 5 for s in (-1, 1) for h in (8.9 * yard,)]
    numbers = []
    for x in range(-40, 41, 10):
        for s in (-1, 1):                                    # they stand upright for the crowd on each side
            for digit, at in zip(str(50 - abs(x)), (-1.35, 0.35)):
                g = LineString(DIGITS[digit])
                if digit == "3":
                    g = unary_union([g, LineString(((0.2, 1), (1, 1)))])
                g = shapely.affinity.translate(shapely.affinity.scale(g, 1.0, 0.9, origin=(0, 0)), at, -18.6 * yard)
                numbers.append(shapely.affinity.translate(g if s < 0 else shapely.affinity.rotate(g, 180, origin=(0, 0)), x * yard, 0))
    marks = unary_union([_lines(*lines, *thin), *(g.buffer(0.13, cap_style="square", join_style="mitre", quad_segs=1) for g in numbers)])
    zones = unary_union([box(s * 50 * yard, -b, s * a, b) if s > 0 else box(-a, -b, -50 * yard, b) for s in (-1, 1)])
    return marks, zones, a


def field_marks(f: Field, played) -> tuple[dict, list]:
    """Everything painted on a grass or turf field for the sports played there, and their goals. Lines of a second sport are yellow."""
    out, gear, main, high = {}, [], "chalk", None
    if "american_football" in played and (got := _american(f)):
        marks, zones, high = got
        out["chalk"], out["turf_dark"], main = f.shape(marks), f.shape(zones), "chalk_yellow"
        for s in (-1, 1):
            gear.append(("posts", f.at(s * (high + 0.1), 0), f.u * -s))
    if (high is None or set(played) - {"american_football"}) and f.wide > 18:
        room = Field.__new__(Field)
        room.__dict__.update(f.__dict__)
        if high is not None:                                 # both sports share the end lines, as at schools
            room.long, room.wide = 2 * high + 3, min(f.wide - 1.0, 71.0)
        lines, end = _soccer(room, high)
        if high is not None:                                 # where two lines meet, the white one stays
            out["chalk_yellow"] = f.shape(lines).difference(out["chalk"])
        else:
            out["chalk"] = f.shape(lines)
        k = min(1.0, room.wide / 60)
        for s in (-1, 1):
            gear.append(("goal", f.at(s * end, 0), f.u * -s, max(4.0, 7.32 * k)))
    return out, gear


def _tennis(u, v):
    a, b, s = 11.885, 5.485, 4.115
    return shapely.affinity.translate(_lines(box(-a, -b, a, b), LineString(((-a, -s), (a, -s))), LineString(((-a, s), (a, s))),
                                             LineString(((-6.4, -s), (-6.4, s))), LineString(((6.4, -s), (6.4, s))),
                                             LineString(((-6.4, 0), (6.4, 0)))), u, v)


def _basketball(a, b):
    k = min(a / 14.0, b / 7.5)
    parts = [box(-a, -b, a, b), LineString(((0, -b), (0, b))), Point(0, 0).buffer(1.8 * k, quad_segs=6)]
    for s in (-1, 1):
        parts.append(LineString(((s * a, -2.45 * k), (s * (a - 5.8 * k), -2.45 * k), (s * (a - 5.8 * k), 2.45 * k), (s * a, 2.45 * k))))
        t = np.linspace(-math.pi / 2, math.pi / 2, 13)
        r = min(6.75 * k, b - 0.4)
        parts.append(LineString([(s * a, -r), *((s * (a - 1.6 * k - r * math.cos(q)), r * math.sin(q)) for q in t), (s * a, r)]))
    return _lines(*parts)


def _home(poly: Polygon):
    """Home plate of a ball field and the direction to second base: the corner opposite the outfield fence."""
    ring = shapely.get_coordinates(shapely.convex_hull(poly).simplify(1.5))[:-1]
    best = None
    for i in range(len(ring)):
        a, b = ring[i - 1] - ring[i], ring[(i + 1) % len(ring)] - ring[i]
        la, lb = np.hypot(*a), np.hypot(*b)
        turn = abs(math.degrees(math.acos(np.clip(a @ b / (la * lb), -1, 1))) - 90)
        score = min(la, lb) - turn * 1.2
        if best is None or score > best[0]:
            way = a / la + b / lb
            best = score, ring[i], way / max(np.hypot(*way), 1e-6)
    return best[1], best[2]


def plan(w: World) -> dict:
    """{material: area} to claim before the lawn, first ones on top. Also sets `w.gear` for `build`."""
    out: dict[str, list] = {m: [] for m in ("chalk", "chalk_yellow", "court_blue", "court_green", "track_red", "track_blue", "track_grey", "turf_dark", "turf", "sand", "gravel", "dirt", "bark")}
    usa = north_american(w)
    w.gear, venues, courts = [], getattr(w, "venues", ()), []
    for v in venues:                                         # tracks with their fields, laid out for the whole map
        for m, g in v.paint.items():
            out[m].append(g)
        w.gear += v.gear
    for a in w.areas:
        if a.cls == "playground" and a.poly.area > 40:
            out["bark"].append(a.poly)
            w.gear.append(("playground", a.poly))
        if a.cls == "track" and a.poly.area > 500:
            if not any(v.outline.intersects(a.poly) for v in venues):
                kind = a.sport.split(";")[0].strip()
                out["dirt" if kind in ("horse_racing", "equestrian", "bmx", "motocross", "dog_racing") or a.surface in ("dirt", "sand", "ground") else
                    "track_grey" if kind in ("motor", "karting", "cycling", "skating", "running_dirt") or a.surface in ("asphalt", "concrete") else "track_red"].append(a.poly)
        if a.cls != "pitch" or a.poly.area < 60:
            continue
        f, sport = Field(a.poly), a.sport.split(";")[0].strip()
        played = {s.strip() for s in a.sport.split(";") if s.strip()}
        if usa and "football" in played:                     # there the word means the American game
            played = played - {"football"} | {"american_football"}
        if sport in GRASSY and any(v.lined and v.inner.intersection(a.poly).area > 0.5 * a.poly.area for v in venues):
            continue
        if a.surface in ("artificial_turf", "artificial", "turf"):
            out["turf"].append(a.poly)
        if sport in ("baseball", "softball", "cricket_nets") or (not sport and f.full < 0.86 and a.poly.area > 1500):
            plate, way = _home(a.poly)
            side = min(27.4, 0.3 * math.sqrt(a.poly.area))
            left, right = (np.array((way[0] * c - way[1] * s, way[0] * s + way[1] * c)) for c, s in ((math.sqrt(.5), math.sqrt(.5)), (math.sqrt(.5), -math.sqrt(.5))))
            plate = plate + way * 3.0
            around = Point(plate + way * side * 0.68).buffer(side * 1.02, quad_segs=8)
            wedge = Polygon((plate - way * 4, plate + left * side * 3, plate + way * side * 4, plate + right * side * 3)).buffer(2.5)
            lawn = Polygon([plate + way * side * 0.19, plate + way * side * 0.707 + (left - right) * side * 0.57,
                            plate + way * side * 1.23, plate + way * side * 0.707 - (left - right) * side * 0.57])
            mound = Point(plate + way * side * 0.67).buffer(2.4, quad_segs=4)
            out["dirt"].append(around.intersection(wedge).union(Point(plate).buffer(3.6, quad_segs=5)).difference(lawn).union(mound).intersection(a.poly.buffer(1)))
            bases = [Polygon([p + d for d in ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25))]) for p in
                     (plate, plate + left * side, plate + right * side, plate + way * side * math.sqrt(2))]
            foul = [LineString((plate + d, plate + d * side * 2.6)).buffer(LINE / 2, cap_style="flat") for d in (left, right)]
            out["chalk"].append(unary_union(bases + foul).intersection(a.poly.buffer(-1)))
            w.gear.append(("backstop", plate - way * 2.6, way))
        elif sport in COURTS or (not sport and a.poly.area < 900 and f.full > 0.9):
            if sport in ("tennis", "pickleball", "padel", "badminton") or (sport == "volleyball"):
                n = max(1, round(f.long / 17)) if f.long > 1.35 * 24 and 20 < f.wide < 48 else 1       # several courts side by side
                turned = n > 1
                courts.append(a.poly if a.poly.area > 430 or sport != "tennis" else a.poly.buffer(3.2, join_style="mitre"))      # many are mapped line to line
                for i in range(n):
                    at = (i + 0.5) * f.long / n - f.long / 2
                    if turned:
                        lines = shapely.affinity.rotate(_tennis(0, 0), 90, origin=(0, 0))
                        lines = shapely.affinity.translate(lines, at, 0)
                        net = f.at(at - 6.4, 0), f.at(at + 6.4, 0)
                    else:
                        k = min(1.0, (f.long - 1) / 23.8, (f.wide - 1) / 11)
                        lines = shapely.affinity.scale(_tennis(0, 0), k, k, origin=(0, 0))
                        net = f.at(0, -6.4 * k), f.at(0, 6.4 * k)
                    out["chalk"].append(f.shape(lines))
                    out["court_blue"].append(f.shape(shapely.convex_hull(lines)))
                    w.gear.append(("net", *net))
            else:
                out["court_blue"].append(a.poly)
                half = f.long > 0 and f.long < 19                                                    # half a court has one hoop
                x, y = min(f.long / 2 - 0.7, 14.0), min(f.wide / 2 - 0.7, 7.5)
                if min(x, y) > 3:
                    out["chalk"].append(f.shape(_basketball(x, y)))
                    for s in ((1,) if half else (-1, 1)):
                        w.gear.append(("hoop", f.at(s * (x + 0.3), 0), f.u * -s))
        elif sport in GRASSY or (not sport and f.full > 0.86):
            marks, gear = field_marks(f, played)
            for m, g in marks.items():
                if m != "turf_dark" or a.surface in ("artificial_turf", "artificial", "turf"):
                    out[m].append(g)
            w.gear += gear
    for g in shapely.get_parts(unary_union(courts).buffer(1.2, join_style="mitre").buffer(-1.2, join_style="mitre")) if courts else ():
        out["court_green"].append(g)                         # courts side by side share their surround and one fence
        w.gear.append(("fence", g))
    return {m: unary_union(g) for m, g in out.items() if g}


# ---------------------------------------------------------------- things that stand there

def _bar(sink, p, q, r=0.05, mat="b_t_white", collide=None):
    """Square tube between two points in space."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    d /= max(np.linalg.norm(d), 1e-6)
    side = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
    side *= r / np.linalg.norm(side)
    up = np.cross(side, d)
    c = [side + up, -side + up, -side - up, side - up]
    ln = float(np.linalg.norm(q - p))
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        sink.face(mat, [p + a, p + b, q + b, q + a], [(0, 0), (2 * r, 0), (2 * r, ln), (0, ln)], collide)
    for e, order in ((p, (3, 2, 1, 0)), (q, (0, 1, 2, 3))):
        sink.face(mat, [e + c[i] for i in order], [(0, 0), (r, 0), (r, r), (0, r)])


def _sheet(sink, pts, mat, collide=None):
    """Thin panel seen from both sides."""
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    sink.face(mat, pts, uv, collide)
    sink.face(mat, pts[::-1], uv[::-1], None)


def _mesh(sink, a, b, z0a, z0b, high, step=0.5, mat="b_t_grey"):
    """Wire netting between two points, drawn as thin bars."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, round(float(np.hypot(*(b - a))) / 2.5))
    for i in range(n + 1):
        p = a + (b - a) * i / n
        z = z0a + (z0b - z0a) * i / n
        _bar(sink, (*p, z - 0.3), (*p, z + high), 0.035, mat, STEEL)
    for h in np.arange(step, high + 0.01, step):
        _bar(sink, (*a, z0a + h), (*b, z0b + h), 0.012 if h < high - 0.01 else 0.03, mat)


def _goal(sink, z, at, way, width):
    side = np.array((-way[1], way[0])) * width / 2
    back = -way * 1.8
    high = 2.44 if width > 6 else 2.0
    l, r = at + side, at - side
    for p in (l, r):
        _bar(sink, (*p, z - 0.1), (*p, z + high), 0.06, collide=STEEL)
        _bar(sink, (*p, z + high), (*(p + back * 0.5), z + high), 0.03)
        _bar(sink, (*(p + back * 0.5), z + high), (*(p + back), z), 0.03, collide=STEEL)
    _bar(sink, (*l, z + high), (*r, z + high), 0.06, collide=STEEL)
    for t in np.linspace(0, 1, 6):
        q0, q1 = l + back * (0.5 + 0.5 * t), r + back * (0.5 + 0.5 * t)
        _bar(sink, (*q0, z + high * (1 - t)), (*q1, z + high * (1 - t)), 0.012)
    for t in np.linspace(0, 1, 9)[1:-1]:
        p = l + (r - l) * t
        _bar(sink, (*(p + back * 0.5), z + high), (*(p + back), z), 0.012)


def _posts(sink, z, at, way):
    """Goal of American football: a cross bar at 10 feet on one bent post, two uprights."""
    side, foot, yellow = np.array((-way[1], way[0])) * 3.56, at - way * 2.0, "b_t_yellow"
    _bar(sink, (*foot, z - 0.2), (*foot, z + 2.3), 0.09, yellow, STEEL)
    _bar(sink, (*foot, z + 2.3), (*at, z + 3.05), 0.08, yellow)
    _bar(sink, (*(at + side), z + 3.05), (*(at - side), z + 3.05), 0.07, yellow, STEEL)
    for p in (at + side, at - side):
        _bar(sink, (*p, z + 3.05), (*p, z + 9.2), 0.05, yellow)


def _mast(sink, z, at, way):
    """Flood lights on a steel pole."""
    side = np.array((-way[1], way[0]))
    _bar(sink, (*at, z - 0.3), (*at, z + 21.5), 0.17, "b_t_grey", STEEL)
    for k in range(3):
        h, o = z + 19.3 + k * 1.05, at + way * 0.25
        _bar(sink, (*(o - side * 2.2), h), (*(o + side * 2.2), h), 0.05, "b_t_grey")
        for s in np.linspace(-1.9, 1.9, 5):
            p, r = o + side * s, side * 0.27
            q = [(*(p - r + way * 0.3), h - 0.3), (*(p + r + way * 0.3), h - 0.3), (*(p + r + way * 0.1), h + 0.25), (*(p - r + way * 0.1), h + 0.25)]
            _sheet(sink, q, "b_t_white")


def _board(sink, z, at, way):
    """Score board on two posts."""
    a, b = at + np.array((way[1], -way[0])) * -3.6, at + np.array((way[1], -way[0])) * 3.6
    f = Frame(sink, b, a, z) if np.dot(Frame(sink, a, b, z).n, way) < 0 else Frame(sink, a, b, z)
    for s in (1.0, 6.0):
        f.box("b_t_grey", s, -0.3, -0.35, s + 0.22, 3.0, -0.1, "fklr", STEEL)
    f.box("b_t_navy", 0, 2.6, -0.35, 7.2, 5.6, 0.0, "fklrtb", STEEL)
    f.box("b_t_white", 0.12, 2.72, 0.0, 7.08, 2.8, 0.03, "f")
    f.box("b_t_white", 0.12, 5.4, 0.0, 7.08, 5.48, 0.03, "f")
    for s0, z0, s1, z1 in ((0.5, 3.9, 2.0, 5.0), (2.7, 4.2, 4.5, 5.0), (5.2, 3.9, 6.7, 5.0), (1.0, 3.1, 1.9, 3.6), (3.2, 3.1, 4.0, 3.6), (5.3, 3.1, 6.2, 3.6)):
        f.box("b_t_black", s0, z0, 0.0, s1, z1, 0.03, "f")


def _gate(sink, w, at, way):
    """The way in: two posts with a beam, both leaves of the gate open, and a booth for tickets inside."""
    side = np.array((-way[1], way[0]))
    a, b = at - side * 2.6, at + side * 2.6
    z = max(float(w.surface(*a)), float(w.surface(*b)))
    for p in (a, b):
        _bar(sink, (*p, z - 0.6), (*p, z + 3.3), 0.13, "b_t_navy", STEEL)
        leaf = p + way * 2.2
        _mesh(sink, p, leaf, float(w.surface(*p)), float(w.surface(*leaf)), 1.8, 0.45)
    lo, hi = sorted((z + 3.0, z + 3.75))
    f = Frame(sink, a - side * 0.2, b + side * 0.2, 0.0)
    f.box("b_t_navy", 0, lo, -0.08, f.length, hi, 0.08, "fklrtb", STEEL)
    for s in (lo + 0.1, hi - 0.16):
        for d in (0.08, -0.1):
            f.box("b_t_white", 0.1, s, d, f.length - 0.1, s + 0.06, d + 0.02, "fk")
    c = at - way * 2.6 + side * 3.9
    k = float(w.surface(*c))
    p, q = c - way * 1.1 - side * 1.1, c + way * 1.1 - side * 1.1
    f = Frame(sink, p, q, k)
    if np.dot(f.n, -side) < 0:
        f = Frame(sink, q, p, k)
    f.box("b_w_metal_grey", 0, -0.4, -2.2, 2.2, 2.5, 0.0, "fklr", "CONCRETE")
    f.box("b_t_navy", -0.25, 2.5, -2.45, 2.45, 2.66, 0.25, "fklrtb", "CONCRETE")
    f.box("b_t_black", 0.45, 1.05, 0.0, 1.75, 1.95, 0.02, "f")
    f.box("b_t_white", 0.35, 0.95, 0.0, 1.85, 1.03, 0.22, "ftblr")


def _hoop(sink, z, at, way):
    side = np.array((-way[1], way[0]))
    face = at + way * 0.9
    _bar(sink, (*at, z - 0.2), (*at, z + 3.2), 0.08, "b_t_dark", STEEL)
    _bar(sink, (*at, z + 3.2), (*face, z + 3.3), 0.05, "b_t_dark")
    a, b = face + side * 0.9, face - side * 0.9
    _sheet(sink, [(*a, z + 2.9), (*b, z + 2.9), (*b, z + 3.95), (*a, z + 3.95)], "b_t_white", STEEL)
    ring = [face + way * (0.35 + 0.23 * math.cos(t)) + side * 0.23 * math.sin(t) for t in np.linspace(0, 2 * math.pi, 9)]
    for p, q in zip(ring, ring[1:]):
        _bar(sink, (*p, z + 3.05), (*q, z + 3.05), 0.02, "b_t_red")


def _net(sink, z, a, b):
    for p in (a, b):
        _bar(sink, (*p, z - 0.1), (*p, z + 1.07), 0.05, "b_t_dark", STEEL)
    _sheet(sink, [(*a, z + 0.9), (*b, z + 0.9), (*b, z + 1.0), (*a, z + 1.0)], "b_t_white")
    for h in np.arange(0.1, 0.9, 0.16):
        _bar(sink, (*a, z + h), (*b, z + h), 0.008, "b_t_dark")


def _swing(sink, z, at, u):
    v = np.array((-u[1], u[0]))
    for s in (-2.2, 2.2):
        for t in (-0.9, 0.9):
            _bar(sink, (*(at + u * s + v * t), z), (*(at + u * s), z + 2.4), 0.05, "b_t_blue", STEEL)
    _bar(sink, (*(at - u * 2.2), z + 2.4), (*(at + u * 2.2), z + 2.4), 0.05, "b_t_blue")
    for s in (-1.0, 1.0):
        for t in (-0.22, 0.22):
            _bar(sink, (*(at + u * (s + t)), z + 0.5), (*(at + u * (s + t)), z + 2.4), 0.012, "b_t_dark")
        c = [at + u * (s + i) + v * j for i, j in ((-.25, -.1), (.25, -.1), (.25, .1), (-.25, .1))]
        _sheet(sink, [(*p, z + 0.5) for p in c], "b_t_black")


def _tower(sink, z, at, u):
    """Climbing tower with a slide, a ladder and a roof."""
    v = np.array((-u[1], u[0]))
    p = [at + u * i + v * j for i, j in ((-.8, -.8), (.8, -.8), (.8, .8), (-.8, .8))]
    for q in p:
        _bar(sink, (*q, z - 0.1), (*q, z + 2.7), 0.06, "b_t_green", STEEL)
    sink.face("b_t_wood", [(*q, z + 1.4) for q in p], [(0, 0), (1.6, 0), (1.6, 1.6), (0, 1.6)], "WOOD_SOLID_MEDIUM")
    sink.face("b_t_wood", [(*q, z + 1.32) for q in p[::-1]], [(0, 0), (1.6, 0), (1.6, 1.6), (0, 1.6)])
    for i in (0, 2):
        _sheet(sink, [(*p[i], z + 1.4), (*p[(i + 1) % 4], z + 1.4), (*p[(i + 1) % 4], z + 2.1), (*p[i], z + 2.1)], "b_t_red", STEEL)
    tip = (*at, z + 3.7)
    eave = [at + (q - at) * 1.25 for q in p]
    for a, b in zip(eave, eave[1:] + eave[:1]):
        sink.face("b_t_red", [(*a, z + 2.7), (*b, z + 2.7), tip], [(0, 0), (2, 0), (1, 1.4)])
        sink.face("b_t_red", [(*b, z + 2.7), (*a, z + 2.7), tip], [(0, 0), (2, 0), (1, 1.4)])
    top, end = at + u * 0.8, at + u * 3.6
    for s in (-0.32, 0.32):
        _bar(sink, (*(top + v * s), z + 1.5), (*(end + v * s), z + 0.35), 0.04, "b_t_blue")
    _sheet(sink, [(*(top - v * 0.3), z + 1.4), (*(end - v * 0.3), z + 0.25), (*(end + v * 0.3), z + 0.25), (*(top + v * 0.3), z + 1.4)], "b_t_steel", STEEL)
    foot = at - u * 1.4
    for s in (-0.3, 0.3):
        _bar(sink, (*(foot + v * s), z), (*(at - u * 0.8 + v * s), z + 1.5), 0.035, "b_t_blue")
    for t in (0.2, 0.4, 0.6, 0.8):
        q = foot + (at - u * 0.8 - foot) * t
        _bar(sink, (*(q - v * 0.3), z + 1.5 * t), (*(q + v * 0.3), z + 1.5 * t), 0.025, "b_t_blue")


def _seesaw(sink, z, at, u):
    v = np.array((-u[1], u[0]))
    _bar(sink, (*(at - v * 0.25), z + 0.45), (*(at + v * 0.25), z + 0.45), 0.07, "b_t_dark")
    _bar(sink, (*at, z), (*at, z + 0.45), 0.07, "b_t_dark", STEEL)
    _bar(sink, (*(at - u * 1.6), z + 0.25), (*(at + u * 1.6), z + 0.8), 0.09, "b_t_red", STEEL)


def _playground(sink, w, poly):
    inner = poly.buffer(-2.8)
    if inner.is_empty:
        return
    f, rnd = Field(poly), np.random.default_rng(zlib.crc32(poly.wkb))
    shapely.prepare(inner)
    spots = [f.at(a, b) for a in np.arange(-f.long / 2 + 4, f.long / 2 - 3, 7.0) for b in np.arange(-f.wide / 2 + 3.5, f.wide / 2 - 2.5, 7.0)] or [f.mid]
    spots = [s for s in spots if shapely.contains_xy(inner, *s)] or [shapely.get_coordinates(inner.representative_point())[0]]
    order = rnd.permutation(len(spots))[:8]
    for n, k in enumerate(order):
        (_tower, _swing, _seesaw)[n % 3](sink, float(w.surface(*spots[k])), spots[k], f.u if n % 2 else f.v)


def build(w: World, tiles, out) -> None:
    """Add the equipment to the ground mesh of the tile it stands on."""
    tree, sinks = shapely.STRtree(tiles), {}
    height = lambda p: float(w.surface(*p))
    for kind, *g in getattr(w, "gear", ()):
        at = g[0].representative_point() if kind in ("playground", "fence") else Point(g[0])
        hit = tree.query(at, predicate="intersects")
        if not len(hit):
            continue
        sink = sinks.setdefault(int(hit[0]), Sink())
        if kind == "playground":
            _playground(sink, w, g[0])
        elif kind == "goal":
            _goal(sink, height(g[0]), *g)
        elif kind == "hoop":
            _hoop(sink, height(g[0]), *g)
        elif kind == "posts":
            _posts(sink, height(g[0]), *g)
        elif kind == "mast":
            _mast(sink, height(g[0]), *g)
        elif kind == "board":
            _board(sink, height(g[0]), *g)
        elif kind == "gate":
            _gate(sink, w, *g)
        elif kind == "net":
            _net(sink, max(map(height, g)), *g)
        elif kind == "backstop":
            at, way = g
            side = np.array((-way[1], way[0]))
            pts = [at + way * 5 + side * 7, at + side * 3.5, at - side * 3.5, at + way * 5 - side * 7]
            for a, b in zip(pts, pts[1:]):
                _mesh(sink, a, b, height(a), height(b), 5.0)
        elif kind == "fence":
            ring = shapely.get_coordinates(shapely.minimum_rotated_rectangle(g[0]).buffer(-0.4, join_style="mitre"))
            for i, (a, b) in enumerate(zip(ring, ring[1:])):
                if i == 0 and np.hypot(*(b - a)) > 6:                                                # the way in
                    a = a + (b - a) * 2.5 / np.hypot(*(b - a))
                _mesh(sink, a, b, height(a), height(b), 3.0, 0.6)
    for i, sink in sinks.items():
        sink.flush(out[i])
