"""Road signs the game has no fitting model of: speed limits, give way, no entry, one way, parking, crossings and street names.

They are small meshes of our own with one or more shared sheets of pictures, drawn here in the style of the country. Nothing
collides with them, so nobody gets stuck on a pole. Stop signs and lights are the game's own models, see `props`.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from . import junctions, osm
from .lanes import MAIN

SHEET, CELL, ROW, COLS = 1024, 128, 40, 4
SYMBOLS = 3                  # rows of symbols at the top of the first sheet
POLE = 0.035
BLADE = (1.25, 0.195)        # size of a street name plate
WHITE, RED, BLACK, BLUE, GREEN, YELLOW = (240, 240, 236), (176, 24, 30), (22, 22, 22), (20, 66, 150), (0, 96, 60), (240, 184, 20)


def country(w) -> str:
    lat, lon = w.lat0, w.lon0
    if 14 < lat < 72 and -170 < lon < -52:
        return "ca" if lat > 49 or lat > 43.6 and -83 < lon < -76 or lat > 45.1 and -76 < lon < -71 else "mx" if lat < 25.8 or lat < 31 and lon < -106.5 else "us"
    return ""


def keeps_left(w) -> bool:
    """Whether traffic keeps left there in real life. Only used to read which way a mapped sign looks; in the game all keep right."""
    lat, lon = w.lat0, w.lon0
    return any(a < lat < b and c < lon < d for a, b, c, d in (
        (49.8, 61, -11, 1.8), (30.5, 46, 129.7, 146), (24, 30.5, 122.9, 132), (5, 30, 68, 92), (5.6, 20, 97.4, 102), (-11, 7, 95, 119.5),
        (-48, -8, 105, 180), (-35, -8, 25, 41), (-35, -17.5, 11.7, 41), (-12, 4, 29.6, 42), (22.1, 22.6, 113.8, 114.5)))


# ---------------------------------------------------------------- pictures

def _font(size):
    return ImageFont.load_default(size)


def _text(d, box, text, colour, size):
    """Centred text, shrunk to fit."""
    x0, y0, x1, y1 = box
    while size > 6:
        a, b, c, e = d.textbbox((0, 0), text, font=_font(size))
        if c - a <= x1 - x0 and e - b <= y1 - y0:
            break
        size -= 1
    d.text(((x0 + x1 - a - c) / 2, (y0 + y1 - b - e) / 2), text, colour, font=_font(size), stroke_width=1 if size > 24 else 0)


def _symbol(kind: str) -> Image.Image:
    """Picture of a sign, four times as large as its cell. The mesh cuts out the outline."""
    n = CELL * 4
    im = Image.new("RGB", (n, n), WHITE)
    d = ImageDraw.Draw(im)
    name, _, value = kind.partition(":")
    if name == "give_way":                                   # point down
        d.rectangle((0, 0, n, n), RED)
        d.polygon(((n * 0.17, n * 0.11), (n * 0.83, n * 0.11), (n * 0.5, n * 0.72)), WHITE)
    elif name == "speed_us" or name == "speed_ca":
        d.rounded_rectangle((n * 0.12, n * 0.02, n * 0.88, n * 0.98), n * 0.05, WHITE, BLACK, n // 50)
        words = ("SPEED", "LIMIT") if name == "speed_us" else ("MAXIMUM",)
        for i, t in enumerate(words):
            _text(d, (n * 0.18, n * (0.07 + 0.17 * i), n * 0.82, n * (0.21 + 0.17 * i)), t, BLACK, 90)
        _text(d, (n * 0.18, n * 0.44, n * 0.82, n * 0.92), value, BLACK, 270)
    elif name == "speed":
        d.ellipse((0, 0, n, n), RED)
        d.ellipse((n * 0.13, n * 0.13, n * 0.87, n * 0.87), WHITE)
        _text(d, (n * 0.2, n * 0.25, n * 0.8, n * 0.75), value, BLACK, 260)
    elif name == "no_entry":
        d.rectangle((0, 0, n, n), RED)
        d.rectangle((n * 0.16, n * 0.4, n * 0.84, n * 0.6), WHITE)
    elif name in ("one_way_l", "one_way_r"):
        d.rectangle((0, 0, n, n), BLACK)
        p = [(0.06, 0.5), (0.24, 0.36), (0.24, 0.44), (0.94, 0.44), (0.94, 0.56), (0.24, 0.56), (0.24, 0.64)]
        d.polygon([(n * (x if name[-1] == "l" else 1 - x), n * y) for x, y in p], WHITE)
    elif name == "one_way":
        d.rectangle((0, 0, n, n), BLUE)
        d.polygon([(n * x, n * y) for x, y in ((0.5, 0.1), (0.78, 0.42), (0.58, 0.42), (0.58, 0.9), (0.42, 0.9), (0.42, 0.42), (0.22, 0.42))], WHITE)
    elif name == "priority":
        d.rectangle((0, 0, n, n), WHITE)
        d.polygon([(n * x, n * y) for x, y in ((0.5, 0.14), (0.86, 0.5), (0.5, 0.86), (0.14, 0.5))], YELLOW)
    elif name == "closed":
        d.ellipse((0, 0, n, n), RED)
        d.ellipse((n * 0.13, n * 0.13, n * 0.87, n * 0.87), WHITE)
    elif name in ("no_parking", "no_stopping"):
        d.ellipse((0, 0, n, n), RED)
        d.ellipse((n * 0.1, n * 0.1, n * 0.9, n * 0.9), BLUE)
        for a, b in (((0.2, 0.2), (0.8, 0.8)), ((0.8, 0.2), (0.2, 0.8)))[:1 if name == "no_parking" else 2]:
            d.line((n * a[0], n * a[1], n * b[0], n * b[1]), RED, int(n * 0.1))
    elif name == "parking":
        d.rectangle((0, 0, n, n), BLUE)
        _text(d, (n * 0.15, n * 0.1, n * 0.85, n * 0.9), "P", WHITE, 400)
    elif name in ("walk", "walk_us"):
        ink = BLACK
        if name == "walk":
            d.rectangle((0, 0, n, n), BLUE)
            d.polygon(((n * 0.5, n * 0.1), (n * 0.92, n * 0.86), (n * 0.08, n * 0.86)), WHITE)
        else:
            d.rectangle((0, 0, n, n), YELLOW)
        d.ellipse((n * 0.46, n * 0.26, n * 0.56, n * 0.36), ink)
        for a, b in (((0.5, 0.38), (0.48, 0.56)), ((0.48, 0.56), (0.40, 0.78)), ((0.48, 0.56), (0.6, 0.78)), ((0.5, 0.42), (0.40, 0.54)), ((0.5, 0.42), (0.61, 0.53))):
            d.line([(n * x, n * y) for x, y in (a, b)], ink, int(n * 0.045))
    return im.resize((CELL, CELL), Image.LANCZOS)


SHORT = {"Street": "St", "Avenue": "Ave", "Road": "Rd", "Drive": "Dr", "Boulevard": "Blvd", "Lane": "Ln", "Court": "Ct", "Place": "Pl", "Parkway": "Pkwy",
         "Highway": "Hwy", "Terrace": "Ter", "Circle": "Cir", "North": "N", "South": "S", "East": "E", "West": "W"}


def _plate(name: str, land: str) -> str | None:
    """Text on a street name plate, or None if the built-in font cannot write it."""
    if land in ("us", "ca"):
        name = " ".join(SHORT.get(t, t) for t in name.split())
    font = _font(24)
    blank = font.getmask("\uffff").getbbox(), bytes(font.getmask("\uffff"))
    for c in set(name) - {" "}:
        m = font.getmask(c)
        if m.getbbox() is None or (m.getbbox(), bytes(m)) == blank:
            return None
    return name


class Sheets:
    """Pictures of a map's signs side by side on as few textures as possible."""

    def __init__(self, land):
        self.land, self.images, self.cells = land, [], {}
        self.symbols = self.names = 0

    def _page(self, i):
        while len(self.images) <= i:
            self.images.append(Image.new("RGB", (SHEET, SHEET), GREEN if self.land in ("us", "ca") else BLUE))
        return self.images[i]

    def symbol(self, kind):
        """(texture, u0, v0, u1, v1) or None when the sheet is full."""
        if kind not in self.cells:
            n = self.symbols
            if n >= SYMBOLS * SHEET // CELL:
                return None
            self.symbols += 1
            x, y = n % (SHEET // CELL) * CELL, n // (SHEET // CELL) * CELL
            self._page(0).paste(_symbol(kind), (x, y))
            self.cells[kind] = "signs0", (x + 1) / SHEET, (y + 1) / SHEET, (x + CELL - 1) / SHEET, (y + CELL - 1) / SHEET
        return self.cells[kind]

    def name(self, text):
        key = "name", text
        if key not in self.cells:
            label = _plate(text, self.land)
            if label is None:
                self.cells[key] = None
                return None
            top = SYMBOLS * CELL
            first, rest = (SHEET - top) // ROW * COLS, SHEET // ROW * COLS
            n = self.names
            page, k = (0, n) if n < first else (1 + (n - first) // rest, (n - first) % rest)
            if page > 2:
                return None
            self.names += 1
            x, y = k % COLS * (SHEET // COLS), k // COLS * ROW + (top if page == 0 else 0)
            wide = SHEET // COLS
            im = Image.new("RGB", (wide * 4, ROW * 4), GREEN if self.land in ("us", "ca") else BLUE)
            d = ImageDraw.Draw(im)
            d.rectangle((10, 10, wide * 4 - 11, ROW * 4 - 11), None, WHITE, 5)
            _text(d, (36, 20, wide * 4 - 36, ROW * 4 - 20), label, WHITE, 100)
            self._page(page).paste(im.resize((wide, ROW), Image.LANCZOS), (x, y))
            self.cells[key] = f"signs{page}", (x + 0.5) / SHEET, (y + 0.5) / SHEET, (x + wide - 0.5) / SHEET, (y + ROW - 0.5) / SHEET
        return self.cells[key]


# ---------------------------------------------------------------- places

class Ground:
    """Finds dry spots beside the carriageway."""

    def __init__(self, w):
        from .traffic import cover
        self.w = w
        self.road = cover(w, "road", "parking", "lot", "drive", "zebra", "mark_white", "mark_yellow")
        self.near = self.road.buffer(0.35, quad_segs=2)
        self.area = w.extent.buffer(-1).difference(w.water.buffer(0.5))
        self.walls = shapely.STRtree([b.poly for b in w.buildings])
        for g in (self.near, self.area):
            shapely.prepare(g)

    def beside(self, at, step):
        """First free point from `at` along the unit vector `step`, within 3.5 m."""
        for d in np.arange(0.0, 3.6, 0.3):
            q = at + step * d
            if shapely.contains_xy(self.area, *q) and not shapely.contains_xy(self.near, *q) \
                    and not len(self.walls.query(shapely.Point(q), predicate="dwithin", distance=0.45)):
                return q
        return None


def spot(road, at, travel, ground, left=False):
    """Free point at the right (or left) kerb for traffic in direction `travel` (+1 along the line), and that direction as a vector."""
    line = LineString(road.line)
    a, b = (np.array(line.interpolate(float(np.clip(at + d, 0, line.length))).coords[0]) for d in (-1, 1))
    u = (b - a) / max(np.hypot(*(b - a)), 1e-6) * travel
    out = np.array((u[1], -u[0])) * (-1 if left else 1)
    q = ground.beside((a + b) / 2 + out * (road.width / 2 + 0.6), out)
    return None if q is None else (q, u)


def plan(w) -> list[tuple]:
    """All signs as (x, y, height, what, direction the picture faces). `what` is a symbol or ("name", text)."""
    land, ground, out = country(w), Ground(w), []
    found = junctions.find(w)
    limits = [r.speed for r in w.roads if r.speed and r.cls in MAIN]
    usual = max(set(limits), key=limits.count) if limits else None
    mapped: list[tuple] = []                                 # signs that are in the map data one by one
    posts: list[tuple] = []                                  # speed signs so far: (name, limit, x, y, direction)

    def put(q, what, face, high=2.1):
        if any(what == s[3] and math.hypot(q[0] - s[0], q[1] - s[1]) < 25 and face @ s[4] > 0.5 for s in mapped):
            return                                           # the real one stands close by
        out.append((float(q[0]), float(q[1]), high, what, face))

    def picture(speed):
        unit = speed[1]
        return f"{'speed_us' if land == 'us' or unit == 'mph' and land else 'speed_ca' if land == 'ca' else 'speed'}:{speed[0]}"

    def limit(r, at, travel):
        if not (MAIN[r.cls] >= 2 or r.speed != usual):
            return
        got = spot(r, at, travel, ground)
        if got is None:
            return
        q, u = got
        for name, v, x, y, ux, uy in posts:
            if v == r.speed and (name == r.name) and u[0] * ux + u[1] * uy > 0 and math.hypot(x - q[0], y - q[1]) < 320:
                return
        posts.append((r.name, r.speed, *q, *u))
        put(q, picture(r.speed), -u)

    for r, at, travel, what in _single(w):
        got = spot(r, at, travel, ground)
        if got is None:
            continue
        if what.startswith("speed:"):
            v, unit = what[6:].split()
            what = picture((int(v), unit))
            posts.append((r.name, (int(v), unit), *got[0], *got[1]))
        elif what == "walk" and land:
            what = "walk_us"
        put(got[0], what, -got[1])
    mapped = list(out)

    paired = _paired(w)
    for j in found:
        for a in j.arms:
            r = a.road
            edge = junctions.trim(a, j)
            if r.bridge or a.free < edge + 6:
                continue
            if a.inbound and a.control == "give_way" and not j.signals:
                got = spot(r, a.at + a.way * (a.sign_at if a.sign_at and a.sign_at > edge else edge + 0.8), -a.way, ground)
                if got:
                    put(got[0], "give_way", -got[1])
            if a.outbound and r.speed and a.free > edge + 25:
                limit(r, a.at + a.way * (edge + 14), a.way)
            if r.oneway and id(r) not in paired and MAIN[r.cls] < 5:
                if not a.outbound:                           # nobody may drive into this arm
                    for left in (False, True) if r.width > 7 else (False,):
                        got = spot(r, a.at + a.way * (edge + 1.5), a.way, ground, left)
                        if got:
                            put(got[0], "no_entry", -got[1])
                elif any(o is not a and o.road.name == r.name and o.road.oneway for o in j.arms):
                    pass                                     # it only runs on
                elif land not in ("us", "ca"):
                    got = spot(r, a.at + a.way * (edge + 1.5), a.way, ground)
                    if got:
                        put(got[0], "one_way", -got[1])
                else:                                        # seen by traffic crossing it, on the far side
                    for o in j.arms:
                        c = float(o.direction[0] * a.direction[1] - o.direction[1] * a.direction[0])
                        if o.inbound and abs(c) > 0.7:
                            got = spot(r, a.at + a.way * (edge + 0.8), a.way, ground, left=c > 0)
                            if got:
                                put(got[0], "one_way_r" if c < 0 else "one_way_l", o.direction, 2.3)
        names = {}
        for a in j.arms:
            if a.road.name:
                names.setdefault(a.road.name, a.direction)
        if len(names) > 1:
            _names(j, names, ground, put)
    for k, at in getattr(w, "zebras", ()):                   # painted crossings without lights
        r = w.roads[k]
        if MAIN[r.cls] >= 2 and not any(j.signals and np.hypot(*(j.point - _point(r, at))) < 32 for j in found):
            for travel in ((1,) if r.oneway else (1, -1)):
                got = spot(r, at - travel * 2.4, travel, ground)
                if got:
                    put(got[0], "walk_us" if land else "walk", -got[1])
    return _apart(out)


def _single(w) -> list[tuple]:
    """Signs mapped one by one as (road, station, direction of the traffic that reads them, what they show)."""
    streets = [r for r in w.roads if r.cls in MAIN and not r.tunnel and not r.bridge and len(r.line) > 1]
    marks = [f for f in w.features if f.cls == "sign"]
    if not streets or not marks:
        return []
    tree, out, left = shapely.STRtree([LineString(r.line) for r in streets]), [], keeps_left(w)
    for f in marks:
        p = shapely.Point(f.x, f.y)
        k = tree.nearest(p)
        r, line = streets[k], tree.geometries[k]
        if line.distance(p) > r.width / 2 + 8:
            continue
        at = line.project(p)
        a, b = (np.array(line.interpolate(float(np.clip(at + d, 0, line.length))).coords[0]) for d in (-1, 1))
        u = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        side = float(u[0] * (f.y - a[1]) - u[1] * (f.x - a[0]))              # positive on the left of the line
        way, look = f.tags.get("direction"), osm.facing(f.tags)
        if r.oneway and f.tags["shows"] != "no_entry":
            travel = 1
        elif way in ("forward", "backward"):
            travel = 1 if way == "forward" else -1
        elif look is not None:                               # the picture looks at those who come
            c = u @ (math.sin(math.radians(look)), math.cos(math.radians(look)))
            if abs(c) < 0.35:
                continue                                     # meant for another street
            travel = 1 if c < 0 else -1
        elif abs(side) > 1.0:
            travel = 1 if (side > 0) == left else -1
        else:
            continue
        out.append((r, at, travel, f.tags["shows"]))
    return out


def _point(r, at):
    return np.array(LineString(r.line).interpolate(at).coords[0])


def _paired(w) -> set[int]:
    """One-way roads that are half of a divided street: nobody needs to be told."""
    one = [r for r in w.roads if r.oneway and r.cls in MAIN and len(r.line) > 1]
    lines = [LineString(r.line) for r in one]
    tree, out = shapely.STRtree(lines), set()
    for r, line in zip(one, lines):
        c = np.array(line.interpolate(0.5, normalized=True).coords[0])
        u = r.line[-1] - r.line[0]
        for q in tree.query(shapely.Point(c), predicate="dwithin", distance=32.0):
            v = one[q].line[-1] - one[q].line[0]
            if one[q].name == r.name and u @ v < -0.7 * np.hypot(*u) * np.hypot(*v):
                out |= {id(r), id(one[q])}
        if r.tags.get("junction") in junctions.ROUND or r.subclass == "link":
            out.add(id(r))
    return out


def _names(j, names, ground, put) -> None:
    """Plates of two streets on one pole in the widest corner."""
    turn = sorted((math.atan2(*a.direction[::-1]), a) for a in j.arms)
    gaps = [((turn[(i + 1) % len(turn)][0] - t) % (2 * math.pi), t, a, turn[(i + 1) % len(turn)][1]) for i, (t, a) in enumerate(turn)]
    corner = [g for g in gaps if 0.5 < g[0] < 2.6 and g[2].road.name != g[3].road.name] or [g for g in gaps if 0.5 < g[0] < 2.6]
    if not corner:
        return
    gap, t, a, b = min(corner, key=lambda g: abs(g[0] - math.pi / 2))
    d = np.array((math.cos(t + gap / 2), math.sin(t + gap / 2)))
    start = (a.road.width + b.road.width) / 4 / max(math.sin(gap / 2), 0.35)
    for more in np.arange(0.5, 9.0, 1.0):
        q = ground.beside(j.point + d * (start + more), d)
        if q is not None:
            break
    else:
        return
    first = [a.road.name, b.road.name, *names]
    for i, name in enumerate(list(dict.fromkeys(n for n in first if n))[:2]):
        u = names[name]
        put(q, ("name", name), np.array((-u[1], u[0])), 2.75 + 0.25 * i)


def _apart(signs, room=1.1):
    """One sign to a pole: a later one that would share the place of another goes under or above it, or away."""
    out, poles = [], []
    for s in signs:
        here = [p for p in poles if math.hypot(p[0] - s[0], p[1] - s[1]) < room]
        named = isinstance(s[3], tuple)
        if here and not (named and all(p[:2] == s[:2] for p in here)):
            if named and here:                               # plates go on top of the sign that stands there
                out.append((*here[0][:2], s[2] + 0.3, *s[3:]))
            continue
        poles.append(s)
        out.append(s)
    return out


# ---------------------------------------------------------------- meshes

def _outline(what):
    """Shape of the plate in units of its picture (0..1, y down) and its size in metres."""
    kind = what.partition(":")[0]
    ring = np.linspace(0, 2 * np.pi, 21)[:-1]
    if kind == "give_way":
        return np.array(((0.02, 0.02), (0.98, 0.02), (0.5, 0.93))), 0.9
    if kind in ("speed", "no_entry", "closed", "no_parking", "no_stopping"):
        return np.column_stack((0.5 + 0.5 * np.cos(ring), 0.5 + 0.5 * np.sin(ring))), 0.75
    if kind in ("speed_us", "speed_ca"):
        return np.array(((0.12, 0.02), (0.88, 0.02), (0.88, 0.98), (0.12, 0.98))), 0.95
    if kind in ("one_way_l", "one_way_r"):
        return np.array(((0.0, 0.33), (1.0, 0.33), (1.0, 0.67), (0.0, 0.67))), 1.0
    if kind in ("walk_us", "priority"):
        return np.array(((0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5))), 1.0
    return np.array(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))), 0.7


def _fan(mb, mat, pts, uv, normal):
    n = len(pts)
    tri = np.array([(0, i, i + 1) for i in range(1, n - 1)])
    p = pts[tri[0]]
    if np.cross(p[1] - p[0], p[2] - p[0]) @ normal < 0:
        tri = tri[:, ::-1]
    mb.add(mat, pts, uv, tri, normals=np.tile(normal, (n, 1)), collide=None)


def build(w, tiles, meshes) -> None:
    """Add all signs to the ground meshes. Sets `w.sheets` {texture name: picture} and `w.poles`."""
    sheets, tree = Sheets(country(w)), shapely.STRtree(tiles)
    w.poles, w.signs, tops = [], [], {}
    for x, y, high, what, face in plan(w):
        named = isinstance(what, tuple)
        cell = sheets.name(what[1]) if named else sheets.symbol(what)
        home = tree.query(shapely.Point(x, y), predicate="intersects")
        if cell is None or not len(home):
            continue
        mb, (tex, u0, v0, u1, v1) = meshes[home[0]], cell
        z = float(w.surface(x, y))
        f = np.asarray(face, float) / max(np.hypot(*face), 1e-6)
        right = np.array((-f[1], f[0]))                      # of someone who looks at the picture
        if named:
            shape, size = np.array(((0.0, 0), (1, 0), (1, 1), (0, 1))), None
            across, down = (shape[:, 0] - 0.5) * BLADE[0], shape[:, 1] * BLADE[1]
        else:
            shape, size = _outline(what)
            across, down = (shape[:, 0] - 0.5) * size, shape[:, 1] * size
        top = z + high + (BLADE[1] if named else size)
        uv = np.column_stack((u0 + shape[:, 0] * (u1 - u0), v0 + shape[:, 1] * (v1 - v0)))
        off = 0.0 if named else POLE + 0.01
        pts = np.column_stack((x + right[0] * across + f[0] * off, y + right[1] * across + f[1] * off, top - down))
        front = np.array((*f, 0.0))
        _fan(mb, tex, pts, uv, front)
        if named:                                            # the same from behind
            uv = np.column_stack((u1 - shape[:, 0] * (u1 - u0), uv[:, 1]))
            _fan(mb, tex, pts - front * 0.02, uv, -front)
        else:
            _fan(mb, "steel", pts - front * 0.02, uv, -front)
        key = round(x, 2), round(y, 2)
        tops[key] = home[0], z, max(top - 0.03, tops.get(key, (0, 0, 0))[2])
        w.signs.append((x, y, what))
    for (x, y), (t, z, top) in tops.items():
        w.poles.append((x, y))
        c = [(x + a * POLE, y + b * POLE) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for p, q in zip(c, c[1:] + c[:1]):
            meshes[t].quad("steel", (*p, z - 0.3), (*q, z - 0.3), (*q, top), (*p, top), (0, 0), (0.05, (top - z) / 2), collide=None)
    w.sheets = {f"signs{i}": np.asarray(im) for i, im in enumerate(sheets.images)}
