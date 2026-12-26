"""Direction signs of highways: exit numbers, routes and towns as they are in the map data, over the lanes and at the exits.

OpenStreetMap writes on a ramp what its sign says (`destination`, `destination:ref`, `junction:ref`), see `osm.py`. The words are
the real ones; how they are laid out, and where exactly a sign stands, follows the habit of the country. A ramp without such words
shows the street it leads to, and nothing if that has no name.
"""
from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import LineString

SHEET, FINE = 1024, 80                                       # points of a sheet, and of a metre of sign
PAGES = 8
GREEN, BLUE, WHITE, BLACK, RED, YELLOW = (0, 96, 60), (12, 74, 150), (240, 240, 236), (22, 22, 22), (176, 24, 30), (240, 190, 30)
GREENS = {"US", "CA", "MX", "IT", "CH", "SE", "CZ", "HR", "SI", "GR", "JP", "KR", "CN", "AU", "NZ", "IN", "BR", "TR", "TW", "MY", "TH", "RS", "BG", "RO", "DO", "PR"}
CLEAR = 5.4                                                  # metres below a sign over the road
HIGHWAY = ("motorway", "trunk")


@dataclasses.dataclass
class Panel:
    number: str = ""                                         # of the exit
    routes: tuple = ()                                       # ("I", "90", "EAST")
    towns: tuple = ()
    arrow: str = ""                                          # "right", "left", "ahead"
    note: str = ""                                           # "1/2 MILE"
    kind: str = "guide"                                      # or "gore": nothing but the word exit


@dataclasses.dataclass
class Guide:
    x: float
    y: float
    travel: np.ndarray                                       # unit vector of the traffic that reads it
    panels: list                                             # [(Panel, metres to the right of (x, y) of its middle)]
    posts: tuple                                             # metres to the right of (x, y)
    over: bool                                               # above the lanes


# ---------------------------------------------------------------- what the data says

def _list(value) -> list[str]:
    return [v.strip() for v in (value or "").split(";") if v.strip() and v.strip().lower() not in ("none", "yes", "no")]


def route(text: str) -> tuple[str, str, str]:
    """("I", "90", "EAST TOLL") from "I 90 East Toll"."""
    m = re.match(r"([A-Za-z]{1,3})[\s-]?(\d+\w?)\b\s*(.*)$", text)
    return (m[1].upper(), m[2], m[3].upper()) if m else ("", text, "")


def words(tags) -> dict:
    """What the sign of a road says, empty if nobody wrote it down."""
    out = {}
    routes = [route(t) for t in _list(tags.get("destination:ref"))]
    towns = [*_list(tags.get("destination:street")), *_list(tags.get("destination"))]
    if routes:
        out["routes"] = tuple(routes[:3])
    if towns:
        out["towns"] = tuple(dict.fromkeys(towns[:3]))
    return out


class _Net:
    """One-way highways and their ramps, linked at their ends."""

    def __init__(self, w):
        self.roads = [r for r in w.roads if r.oneway and len(r.line) > 1 and (r.cls in HIGHWAY or r.subclass == "link")]
        self.lines = {id(r): LineString(r.line) for r in self.roads}
        self.into, self.out, self.streets = {}, {}, {}
        for r in self.roads:
            for key, f in r.connectors:
                if f > 1e-6:
                    self.into.setdefault(key, []).append((r, f))
                if f < 1 - 1e-6:
                    self.out.setdefault(key, []).append((r, f))
        known = {id(r) for r in self.roads}
        for r in w.roads:
            if r.drivable and id(r) not in known and r.cls != "service":
                for key, _ in r.connectors:
                    self.streets.setdefault(key, []).append(r)

    def point(self, r, f, by=0.0):
        """Point on a road `by` metres after a fraction of it, and the direction there."""
        line = self.lines[id(r)]
        s = float(np.clip(f * line.length + by, 0, line.length))
        a, b = (np.array(line.interpolate(float(np.clip(s + d, 0, line.length))).coords[0]) for d in (-1.0, 1.0))
        return np.array(line.interpolate(s).coords[0]), (b - a) / max(np.hypot(*(b - a)), 1e-6)

    def ends(self, r):
        first = next((k for k, f in r.connectors if f < 1e-6), None)
        return first, next((k for k, f in r.connectors if f > 1 - 1e-6), None)

    def back(self, r, f, far):
        """(road, fraction) of the place `far` metres before a place, along the same highway, or None."""
        for _ in range(60):
            line = self.lines[id(r)]
            if f * line.length >= far:
                return r, f - far / line.length
            far -= f * line.length
            before = [(o, g) for o, g in self.into.get(self.ends(r)[0], ()) if o is not r and g > 1 - 1e-6 and (o.subclass == "link") == (r.subclass == "link")]
            if not before:
                return None
            _, u = self.point(r, 0.0)
            r, f = max(before, key=lambda q: self.point(q[0], 1.0)[1] @ u)
        return None

    def says(self, r, f, name=True) -> dict:
        """The words of a ramp that begins at a fraction of a road, from its next pieces if it has none itself."""
        out, far = {}, 0.0
        for _ in range(12):
            if "number" not in out and r.tags.get("junction:ref"):
                out["number"] = r.tags["junction:ref"].split(";")[0].strip()
            got = words(r.tags)
            if got:
                return out | got
            far += self.lines[id(r)].length * (1 - f)
            key = self.ends(r)[1]
            streets = [s for s in self.streets.get(key, ()) if s.name]
            if streets:
                return out | {"towns": (streets[0].name,)} if name else {}
            following = self.out.get(key, ())
            if len(following) != 1 or far > 2500:
                return {}
            r, f = following[0]
            if r.subclass != "link":                         # it has joined another highway
                refs = _list(r.tags.get("ref"))
                return out | {"routes": tuple(route(t) for t in refs[:2])} if refs and name else {}
        return {}


# ---------------------------------------------------------------- where signs stand

def _size(p: Panel) -> tuple[float, float]:
    """Width and height in metres, without the tab of the number."""
    if p.kind == "gore":
        return max(1.5, 0.42 * len(p.number) + 0.6), 1.7 if p.number else 1.2
    wide = max([_wide(t) * 0.24 for t in p.towns] + [sum(0.95 + 0.2 * len(b) + 0.25 * len(c) for _, b, c in p.routes[:2])] + [0.27 * len(p.note)]) + 0.7
    high = 0.35 + (1.0 if p.routes else 0) + 0.58 * len(p.towns) + (0.5 if p.note else 0)
    if p.arrow:
        wide += 0.9
    return float(np.clip(wide, 2.4, 6.5)), max(high, 1.3)


def _wide(text) -> float:
    return sum(1.6 if ord(c) > 0x2E80 else 1.0 for c in text)


def tab(p: Panel) -> float:
    return 0.62 if p.number and p.kind == "guide" else 0.0


def plan(w) -> list[Guide]:
    """All direction signs of a whole map."""
    from .signs import country
    net, out = _Net(w), []
    if not net.roads:
        return []
    land = country(w)
    streets = [r for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    tree = shapely.STRtree([LineString(r.line) for r in streets])
    walls = shapely.STRtree([b.poly for b in w.buildings])
    room = w.extent.buffer(-3).difference(w.water)
    shapely.prepare(room)

    def free(q, gap=0.8):
        p = shapely.Point(q)
        return bool(shapely.contains_xy(room, *q)) and not len(walls.query(p, predicate="dwithin", distance=1.0)) \
            and all(tree.geometries[k].distance(p) > streets[k].width / 2 + gap for k in tree.query(p, predicate="dwithin", distance=12.0))

    def put(r, f, panels, over, side=1, shifts=(0, -12, 12, -25, 25, -40, -60)):
        """Stand a sign at a place of a road, or somewhat before or after it where there is no room."""
        line = net.lines[id(r)]
        if r.bridge or r.tunnel:
            return False
        total = sum(_size(p)[0] for p in panels) + 0.25 * (len(panels) - 1)
        for by in shifts:
            s = f * line.length + by
            if not 0 <= s <= line.length:
                continue
            at, u = net.point(r, 0.0, s)
            right = np.array((u[1], -u[0]))
            if any(np.hypot(*(at - (g.x, g.y))) < 28 and g.travel @ u > 0.7 and g.over == over for g in out):
                continue
            half = r.width / 2
            if over:
                posts = next(((-a, b) for b in (half + 1.2, half + 2.5, half + 4.0) if free(at + right * b)
                              for a in (half + 1.2, half + 2.0, half + 3.5) if free(at - right * a)), None)
                if posts is None or not shapely.contains_xy(room, *at):
                    continue
                start = (posts[1] - 0.4 - total) if side > 0 else posts[0] + 0.4
                start = max(start, posts[0] + 0.3)
                if start + total > posts[1] + 1.5:
                    continue
            else:
                start = half + 2.0 if side > 0 else -half - 2.0 - total
                posts = (start + 0.18 * total, start + 0.82 * total)
                if not all(free(at + right * p, 0.6) for p in (*posts, start, start + total)):
                    continue
            hung = []
            for p in panels:
                wide = _size(p)[0]
                hung.append((p, start + wide / 2))
                start += wide + 0.25
            out.append(Guide(float(at[0]), float(at[1]), u, hung, posts, over))
            return True
        return False

    advance = ((805.0, "1/2 MILE"), (1609.0, "1 MILE")) if land == "us" else ((500.0, "500 m"), (1000.0, "1000 m"))
    for key, ways in net.out.items():
        mine = [q for q in net.into.get(key, ()) if q[0].cls in HIGHWAY]
        if not mine:
            if key in net.streets and len(ways) == 1 and ways[0][0].subclass == "link" and ways[0][0].cls in HIGHWAY:
                r, f = ways[0]                               # from a street onto the highway
                said = net.says(r, f, name=False)
                if said:
                    put(r, f, [Panel("", said.get("routes", ()), said.get("towns", ()))], False, 1,
                        [f * net.lines[id(r)].length * 0 + d for d in (12, 20, 30, 45)])
            continue
        if len(ways) < 2:
            continue
        r, f = max(mine, key=lambda q: (q[0].subclass != "link", q[0].width))
        _, u = net.point(r, f)
        ahead = {id(o): net.point(o, g, 45.0)[0] - net.point(o, g)[0] for o, g in ways}
        turn = lambda o: float(np.arctan2(u[0] * ahead[id(o)][1] - u[1] * ahead[id(o)][0], ahead[id(o)] @ u))       # positive to the left
        ways = sorted(ways, key=lambda q: -turn(q[0]))
        main = [q for q in ways if q[0].subclass != "link"] if r.subclass != "link" else []
        panels, exits = [], []
        for o, g in ways:
            leaves = not any(o is m for m, _ in main) or len(main) > 1
            said = net.says(o, g) if leaves else words(o.tags)
            if not said:
                continue
            bend = turn(o) - (turn(main[0][0]) if len(main) == 1 else float(np.mean([turn(q) for q, _ in ways])))
            arrow = "ahead" if not leaves else "right" if bend < 0 else "left"
            p = Panel(said.get("number", "") if leaves else "", said.get("routes", ()), said.get("towns", ()), arrow)
            panels.append(p)
            if leaves:
                exits.append((o, g, p))
        if not exits:
            continue
        side = 1 if exits[-1][2].arrow == "right" else -1
        gone = net.back(r, f, 15.0)
        if gone and not put(*gone, panels, True, side) and len(panels) > len(exits):
            put(*gone, [p for *_, p in exits], True, side)
        if r.subclass == "link" or not main:
            continue
        for far, note in advance:
            gone = net.back(r, f, far)
            for *_, p in exits[:1] if gone else ():
                put(*gone, [dataclasses.replace(p, arrow="", note=note)], False, 1, (0, -20, 20, -40, 40, -70, 70))
        for o, g, p in exits:                                # where the two part
            for d in range(12, 130, 4):
                (a, ua), (b, _) = net.point(main[0][0], main[0][1], d), net.point(o, g, d)
                small = Panel(p.number, arrow=p.arrow, kind="gore")
                apart = float(np.hypot(*(b - a)))
                if apart > (main[0][0].width + o.width) / 2 + _size(small)[0] + 1.0:
                    q = a + (b - a) / apart * (main[0][0].width + 2 * apart - o.width) / 4       # half way between the kerbs
                    if free(q, 0.3) and not (o.bridge or main[0][0].bridge):
                        out.append(Guide(float(q[0]), float(q[1]), ua, [(small, 0.0)], (0.0,), False))
                    break
    return out


def of(w) -> list[Guide]:
    """The signs of a map, planned once for all its blocks."""
    if getattr(w, "guides", None) is None:
        w.guides = plan(w)
    return w.guides


# ---------------------------------------------------------------- pictures

def _shield(d, box, kind, number, us, ground):
    """Badge of a route: the outlines of American routes, plain boxes elsewhere."""
    from .signs import _text
    x0, y0, x1, y1 = box
    n, k = x1 - x0, y1 - y0
    at = lambda *p: [(x0 + n * a, y0 + k * b) for a, b in p]
    if us and kind == "I":
        shape = at((0.5, 0), (0.78, 0.07), (0.94, 0.02), (1, 0.3), (0.97, 0.6), (0.8, 0.83), (0.5, 1), (0.2, 0.83), (0.03, 0.6), (0, 0.3), (0.06, 0.02), (0.22, 0.07))
        d.polygon(shape, BLUE)
        d.polygon(at((0.5, 0), (0.78, 0.07), (0.94, 0.02), (0.99, 0.25), (0.01, 0.25), (0.06, 0.02), (0.22, 0.07)), RED)
        d.line([*shape, shape[0]], WHITE, max(2, int(k * 0.04)))
        _text(d, (x0 + n * 0.12, y0 + k * 0.3, x1 - n * 0.12, y0 + k * 0.8), number, WHITE, int(k * 0.6))
    elif us and kind == "US":
        d.polygon(at((0.5, 0), (0.75, 0.06), (0.92, 0), (1, 0.14), (0.95, 0.35), (1, 0.62), (0.85, 0.86), (0.5, 1), (0.15, 0.86), (0, 0.62), (0.05, 0.35), (0, 0.14), (0.08, 0), (0.25, 0.06)), WHITE)
        _text(d, (x0 + n * 0.12, y0 + k * 0.2, x1 - n * 0.12, y0 + k * 0.8), number, BLACK, int(k * 0.62))
    elif us:
        d.rounded_rectangle(box, k * 0.12, WHITE)
        _text(d, (x0 + n * 0.08, y0 + k * 0.04, x1 - n * 0.08, y0 + k * 0.26), kind, BLACK, int(k * 0.22))
        _text(d, (x0 + n * 0.08, y0 + k * 0.28, x1 - n * 0.08, y0 + k * 0.94), number, BLACK, int(k * 0.62))
    else:
        d.rounded_rectangle((x0, y0 + k * 0.12, x1, y0 + k * 0.88), k * 0.12, GREEN if kind == "E" else ground, WHITE, max(2, int(k * 0.05)))
        _text(d, (x0 + n * 0.08, y0 + k * 0.16, x1 - n * 0.08, y0 + k * 0.84), f"{kind} {number}".strip(), WHITE, int(k * 0.55))


def _arrow(d, x, y, n, which, colour=WHITE):
    """Arrow in a square of side n around (x, y)."""
    turn = {"ahead": 0.0, "right": math.pi / 4, "left": -math.pi / 4}[which]
    c, s = math.cos(turn), math.sin(turn)
    shape = ((0, -0.5), (0.34, -0.1), (0.12, -0.16), (0.12, 0.5), (-0.12, 0.5), (-0.12, -0.16), (-0.34, -0.1))
    d.polygon([(x + n * (a * c - b * s), y + n * (a * s + b * c)) for a, b in shape], colour)


def draw(p: Panel, land: str, place: str) -> Image.Image:
    """Picture of a sign, its number on top. What is outside the sign keeps its colour; the mesh cuts it."""
    from .signs import _text, _writes
    us, k = land == "us", FINE * 2
    ground = GREEN if land or place in GREENS else BLUE
    wide, high = _size(p)
    top = tab(p)
    im = Image.new("RGB", (round(wide * k), round((high + top) * k)), ground)
    d = ImageDraw.Draw(im)
    m = lambda *v: tuple(a * k for a in v)
    frame = lambda *b: d.rounded_rectangle(m(b[0] + 0.05, b[1] + 0.05, b[2] - 0.05, b[3] - 0.05), 0.1 * k, None, WHITE, int(0.04 * k))
    if p.kind == "gore":
        frame(0, 0, wide, high)
        word = "EXIT" if land in ("us", "ca") or place in ("GB", "IE", "AU", "NZ", "IN", "ZA") else {"FR": "Sortie", "DE": "Ausfahrt", "AT": "Ausfahrt", "CH": "Ausfahrt", "ES": "Salida", "MX": "Salida",
                "IT": "Uscita", "NL": "Uit", "BE": "Uit", "PT": "Saída", "PL": "Zjazd", "CZ": "Exit", "SE": "Avfart", "NO": "Avkjøring", "DK": "Frakørsel"}.get(place, "Exit")
        _text(d, m(0.15, 0.12, wide - 0.15, 0.5), word, WHITE, int(0.45 * k))
        if p.number:
            _text(d, m(0.15, 0.55, wide - 0.15, 1.02), p.number, WHITE, int(0.55 * k))
        _arrow(d, wide / 2 * k, (high - 0.36) * k, 0.45 * k, p.arrow or "right")
        return im.resize((round(wide * FINE), round(high * FINE)), Image.LANCZOS)
    if top:
        x0, x1 = tab_place(p)
        frame(x0, 0, x1, top + 0.05)
        _text(d, m(x0 + 0.15, 0.13, x1 - 0.15, top - 0.08), f"EXIT {p.number}" if land in ("us", "ca") else p.number, WHITE, int(0.42 * k))
    frame(0, top, wide, top + high)
    inside = (1.0 if p.routes else 0) + 0.58 * len(p.towns) + (0.5 if p.note else 0)
    y, right = top + (high - inside) / 2 + 0.02, wide - 0.2
    if p.arrow:
        _arrow(d, (wide - 0.55) * k, (top + high / 2) * k, 0.85 * k, p.arrow)
        right = wide - 1.05
    if p.routes:
        want = [0.8 + (0.25 if len(b) > 2 else 0) + (0.0 if us else 0.35) + (0.12 + 0.24 * len(c) if c else 0) for _, b, c in p.routes]
        while len(want) > 1 and sum(want) + 0.2 * len(want) > right - 0.2 + 0.8:
            want.pop()
        shrink = min(1.0, (right - 0.2) / (sum(want) + 0.2 * (len(want) - 1)))
        x = 0.2 + (right - 0.2 - shrink * (sum(want) + 0.2 * (len(want) - 1))) / 2
        for (a, b, c), long in zip(p.routes, want):
            badge = long - (0.12 + 0.24 * len(c) if c else 0)
            _shield(d, m(x, y + 0.05, x + badge * shrink, y + 0.05 + 0.8), a, b, us, ground)
            if c:
                at, each = x + (badge + 0.1) * shrink, 0.24 * shrink
                for word in sorted(c.split(), key="TOLL".__eq__):       # the direction first
                    _text(d, m(at, y + 0.2, at + each * len(word), y + 0.72), word, YELLOW if word == "TOLL" else WHITE, int(0.42 * k))
                    at += each * (len(word) + 0.6)
            x += (long + 0.2) * shrink
        y += 1.0
    for t in p.towns:
        if _writes(t) is not None:
            _text(d, m(0.2, y + 0.02, right, y + 0.52), t, WHITE, int(0.5 * k))
        y += 0.58
    if p.note:
        _text(d, m(0.2, y, right, y + 0.42), p.note, WHITE, int(0.44 * k))
    return im.resize((round(wide * FINE), round((high + top) * FINE)), Image.LANCZOS)


def tab_place(p: Panel) -> tuple[float, float]:
    """From where to where the tab with the number reaches: on the side of the exit."""
    wide = _size(p)[0]
    long = min(wide, 0.3 * (len(p.number) + 5) + 0.3)
    return (0.0, long) if p.arrow == "left" else (wide - long, wide)


class Sheets:
    """Pictures of signs in rows on as few sheets as possible."""

    def __init__(self, w):
        from .signs import country
        self.land, self.place = country(w), getattr(w, "country", "") or ""
        self.images, self.cells, self.x, self.y, self.row = [], {}, SHEET, SHEET, 0

    def cell(self, p: Panel):
        key = dataclasses.astuple(p)
        if key not in self.cells:
            im = draw(p, self.land, self.place)
            if self.x + im.width > SHEET:
                self.x, self.y, self.row = 0, self.y + self.row, 0
            if self.y + im.height > SHEET or not self.images:
                if len(self.images) == PAGES:
                    return None
                self.images.append(Image.new("RGB", (SHEET, SHEET), GREEN))
                self.x = self.y = self.row = 0
            self.images[-1].paste(im, (self.x, self.y))
            self.cells[key] = f"guide{len(self.images) - 1}", self.x, self.y, im.width, im.height
            self.x, self.row = self.x + im.width + 4, max(self.row, im.height + 4)
        return self.cells[key]


# ---------------------------------------------------------------- meshes

def build(w, tiles, meshes) -> None:
    """Add the signs to the ground meshes, their pictures to `w.sheets` and their posts to `w.poles`."""
    from .signs import _bar, _fan
    sheets, tree = Sheets(w), shapely.STRtree(tiles)
    for g in of(w):
        home = tree.query(shapely.Point(g.x, g.y), predicate="intersects")
        if not len(home):
            continue
        mb, u = meshes[home[0]], g.travel
        right, face = np.array((u[1], -u[0])), np.array((*-u, 0.0))
        spot = lambda s, off=0.0: (g.x + right[0] * s + u[0] * off, g.y + right[1] * s + u[1] * off)
        floor = float(w.surface(g.x, g.y))
        base = floor + CLEAR if g.over else max(float(w.surface(*spot(s))) for s in g.posts) + (1.5 if len(g.posts) == 1 else 1.9)
        high = 0.0
        for p, middle in g.panels:
            cell = sheets.cell(p)
            if cell is None:
                continue
            tex, px, py, cw, ch = cell
            (wide, tall), top = _size(p), tab(p)
            high = max(high, tall)
            pieces = [(0.0, wide, 0.0, tall)]
            if top:
                pieces.append((*tab_place(p), tall, tall + top))
            for a, b, low, up in pieces:
                pts = np.array([(*spot(middle - wide / 2 + s, -0.24 if g.over else -0.1), base + z) for s, z in ((a, up), (b, up), (b, low), (a, low))])
                uv = np.array([((px + 0.5 + s / wide * (cw - 1)) / SHEET, (py + 0.5 + (tall + top - z) / (tall + top) * (ch - 1)) / SHEET) for s, z in ((a, up), (b, up), (b, low), (a, low))])
                _fan(mb, tex, pts, uv, face)
                _fan(mb, "steel", pts - face * 0.03, uv, -face)
        if not high:
            continue
        for s in g.posts:
            at = spot(s)
            w.poles.append(at)
            _bar(mb, at, float(w.surface(*at)) - 0.3, base + (high if g.over else 0.9 * high), 0.16 if g.over else 0.07)
        if g.over:
            for z in (base + 0.35 * high, base + 0.8 * high):
                _beam(mb, spot(g.posts[0]), spot(g.posts[1]), z, 0.09)
    w.sheets |= {f"guide{i}": np.asarray(im) for i, im in enumerate(sheets.images)}


def _beam(mb, a, b, z, half) -> None:
    """Horizontal square bar."""
    a, b = np.array(a), np.array(b)
    u = (b - a) / np.hypot(*(b - a))
    n = np.array((-u[1], u[0])) * half
    ring = [(n, half), (-n, half), (-n, -half), (n, -half)]
    long = float(np.hypot(*(b - a)))
    for (p, h), (q, k) in zip(ring, ring[1:] + ring[:1]):
        mb.quad("steel", (*(b + p), z + h), (*(a + p), z + h), (*(a + q), z + k), (*(b + q), z + k), (0, 0), (long / 2, 0.05), collide=None)
