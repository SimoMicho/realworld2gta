"""Rooms one can walk into behind the doors of shops, cafes, barbers, police stations and other public places.

`design` picks the buildings and measures the space behind their doors, `draw` builds the room with its furniture. Everything is
plain geometry: a doorway without a door leaf, floor, walls, ceiling and furniture that carry collision. The far version of a building is also its
collision shape, so it gets walls of the material SOLID there, which is never drawn, with a gap at every door.
To furnish another kind of place: add it to KINDS and, if none of the layouts fits, write one.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from . import people
from .elevations import ROOM_WALL as WALL
from .elevations import Elevation
from .facades import TRIMS, cell, pattern, rng_for
from .mesh import triangulate
from .plans import Plan, Site
from .shapes import Frame, Sink

SOLID = "x_solid"                                            # collision without a picture
LEAST = (3.0, 3.4)                                           # width and depth below which a room is not worth it
MOST = (11.0, 10.0)
SKY, INDOOR = 0.5, 0.85                                      # daylight and lamp light inside, see `look`

# use: (layout, floor, wall, what stands on the shelves)
KINDS = {
    "police": ("station", "tile", "blue", "books"), "fire": ("station", "tile", "red", "tools"), "court": ("station", "wood", "cream", "books"),
    "post": ("station", "tile", "cream", "boxes"), "bank": ("station", "carpet", "cream", "books"), "hotel": ("station", "carpet", "cream", "books"),
    "hospital": ("clinic", "tile", "white", "boxes"), "doctor": ("clinic", "tile", "white", "boxes"), "optician": ("shop", "wood", "white", "boxes"),
    "barber": ("barber", "check", "cream", "bottles"), "hair": ("barber", "tile", "white", "bottles"), "tattoo": ("barber", "check", "red", "bottles"),
    "cafe": ("cafe", "wood", "cream", "bottles"), "bakery": ("cafe", "tile", "cream", "bread"), "ice": ("cafe", "check", "white", "bread"),
    "restaurant": ("cafe", "wood", "red", "bottles"), "pizza": ("cafe", "check", "cream", "bottles"), "burger": ("cafe", "check", "white", "boxes"),
    "bar": ("bar", "wood", "green", "bottles"), "library": ("library", "carpet", "cream", "books"), "books": ("library", "wood", "cream", "books"),
    "convenience": ("shop", "tile", "white", "food"), "supermarket": ("shop", "tile", "white", "food"), "liquor": ("shop", "wood", "cream", "bottles"),
    "butcher": ("cafe", "tile", "white", "food"), "pharmacy": ("shop", "tile", "white", "boxes"), "hardware": ("shop", "tile", "white", "tools"),
    "electronics": ("shop", "carpet", "white", "screens"), "gifts": ("shop", "wood", "cream", "boxes"), "flowers": ("shop", "tile", "green", "plants"),
    "clothes": ("clothes", "wood", "white", "clothes"), "jewelry": ("shop", "carpet", "cream", "boxes"), "pets": ("shop", "tile", "green", "food"),
    "laundry": ("laundry", "check", "white", "boxes"), "gym": ("gym", "carpet", "white", "tools"), "museum": ("gallery", "wood", "white", "books"),
    "gallery": ("gallery", "wood", "white", "books"),
}
FIRST = ("police", "barber", "fire", "hospital", "library", "post", "bank", "bar", "museum")       # rare or asked for: always chosen


@dataclasses.dataclass
class Room:
    use: str
    edge: object                                             # the plans.Edge it lies behind
    x0: float                                                # along the wall, seen from the street
    x1: float
    deep: float                                              # from the inner face of the front wall
    high: float
    floor: float                                             # relative to the floor level of the building
    door: tuple[float, float, float]                         # start, end and top of the doorway
    panes: list                                              # openings of shop windows
    seed: int = 0
    people: list = dataclasses.field(default_factory=list)   # people.Person, once it is drawn


# ---------------------------------------------------------------- where

def design(site: Site, made: list[Plan]) -> None:
    """Fill `plan.rooms`. Needs the doors, so it runs after `yards` has placed them."""
    w = site.w
    if getattr(w, "rooms_done", False):
        return
    w.rooms_done = True
    found, limit = [], w.options.rooms
    if not limit:
        return
    for plan in made:
        b = plan.b
        at = b.poly.representative_point()
        if not w.mine(at.x, at.y) or plan.raised or b.special or pattern("b_w_" + plan.look.wall) == "curtain" or plan.kind not in ("commercial", "civic", "apartments", "house", "office"):
            continue
        body = Polygon(plan.tiers[0].rings[0], plan.tiers[0].rings[1:]).buffer(-0.12)
        taken = []
        for number, e in enumerate(plan.tiers[0].edges[0], 1):
            whole = e.front and b.use in KINDS and plan.kind in ("civic", "office")
            if len(plan.tiers[0].levels) < 2 or e.length < 3.4 or not (whole or e.shops or b.use in KINDS and e.front):
                continue
            for r in _behind(site, plan, e, number, body, whole):
                spot = _floor(e, r)
                if not any(spot.intersects(t) for t in taken):
                    taken.append(spot)
                    found.append((plan, r))
    order = np.random.default_rng(7).permutation(len(found))
    order = sorted(order, key=lambda i: found[i][1].use not in FIRST)
    for i in order[:limit]:
        found[i][0].rooms.append(found[i][1])


def _floor(e, r: Room) -> Polygon:
    f = Frame(None, e.a, e.b, 0.0)
    return Polygon([f.at(s, 0, -d)[:2] for s, d in ((r.x0, WALL - 0.05), (r.x1, WALL - 0.05), (r.x1, WALL + r.deep + 0.1), (r.x0, WALL + r.deep + 0.1))])


def _behind(site, plan, e, number, body, whole):
    """The rooms behind one wall: one per shop unit, or one behind the entrance of a public building."""
    tier = plan.tiers[0]
    shops = plan.level_shops(e)
    if not shops and not whole or abs(sum(e.ground)) > 2.6:
        return
    front = Elevation(Sink(), site, plan, tier, e, number, True, len(plan.tiers) == 1)
    front._ground_floor(plan.basements(e))                   # as it will be drawn: the same dice are thrown again
    doors = [o for o in front.openings if o.kind in ("glassdoor", "gate", "door") and -0.02 <= o.z0 < 0.3]
    units = plan.units(e) if shops else [(0.0, e.length, plan.b.use)]
    for i, (a, c, use) in enumerate(units):
        inside = [o for o in doors if o.s0 > a and o.s1 < c]
        if use not in KINDS or not inside:
            continue
        o = min(inside, key=lambda q: abs(q.mid - (a + c) / 2))
        x0, x1 = max(a + 0.16, o.mid - MOST[0] / 2), min(c - 0.16, o.mid + MOST[0] / 2)
        high = min(tier.levels[1] - 0.22, 3.6)
        if x1 - x0 < LEAST[0] or high < o.z1 + 0.08:
            continue
        r = Room(use, e, x0, x1, 0.0, high, o.z0, (o.s0, o.s1, o.z1), [], plan.seed + i)
        for deep in np.arange(MOST[1], LEAST[1] - 0.01, -0.5):
            r.deep = float(deep)
            if body.contains(_floor(e, r)):
                break
        else:
            continue
        f = Frame(None, e.a, e.b, plan.z)
        spots = [f.at(s, 0, -d)[:2] for s in np.linspace(x0, x1, 5) for d in np.linspace(0, WALL + r.deep, 5)]
        if max(site.height(p) for p in spots) - plan.z > r.floor - 0.02:      # the hill would come through the floor
            continue
        r.panes = [q for q in front.openings if q.kind == "shop" and q.s0 > x0 and q.s1 < x1 and q.z1 < high] if shops else []
        yield r


def holes(plan: Plan, edge) -> list[Room]:
    return [r for r in plan.rooms if r.edge is edge]


def solid_wall(sink: Sink, plan: Plan, edge, top: float) -> None:
    """Collision for a wall with doorways in it, for the far version."""
    f = Frame(sink, edge.a, edge.b, plan.z)
    gaps = unary_union([box(r.door[0], -1.0, r.door[1], r.door[2]) for r in holes(plan, edge)])
    left = box(0, 0, f.length, top).difference(gaps)
    for part in getattr(left, "geoms", [left]):
        xy, tris = triangulate(part)
        sink.meshes.append((SOLID, "CONCRETE", [f.at(s, z) for s, z in xy], xy, tris))


# ---------------------------------------------------------------- shell

class Inside:
    """Local axes of a room: x along the front wall, y away from it, z up from the floor."""

    def __init__(self, sink: Sink, plan: Plan, r: Room):
        self.f, self.r = Frame(sink, r.edge.a, r.edge.b, plan.z + r.floor), r
        self.rnd = np.random.default_rng(r.seed)
        self.x0, self.x1, self.deep, self.high = r.x0, r.x1, r.deep, r.high - r.floor
        self.door = (r.door[0] + r.door[1]) / 2
        self.busy: list[Polygon] = []
        self.back = r.deep                                   # visitors stay in front of this
        self.spots: list[people.Spot] = []
        self.keep(r.door[0] - 0.3, 0, r.door[1] + 0.3, min(1.8, r.deep / 2))

    def keep(self, x0, y0, x1, y1):
        self.busy.append(box(x0, y0, x1, y1))

    def spot(self, kind, x, y, look, z=0.0):
        """Somebody could stand or sit here, see `people`."""
        self.spots.append(people.Spot(kind, float(x), float(y), z, look))

    def stand(self, kind, x, y, look) -> bool:
        """The same for a place on the floor, if nothing is there. It is taken then."""
        q = people.APART / 2
        if not self.free(x - q, y - q, x + q, y + q):
            return False
        self.keep(x - q, y - q, x + q, y + q)
        self.spot(kind, x, y, look)
        return True

    def place(self, x, y, z, look):
        """Position on the map and heading of a spot."""
        (ux, uy), (nx, ny) = self.f.u, self.f.n
        return self.f.at(x, z, -WALL - y), people.heading(ux * look[0] - nx * look[1], uy * look[0] - ny * look[1])

    def free(self, x0, y0, x1, y1, gap=0.0) -> bool:
        spot = box(x0 - gap, y0 - gap, x1 + gap, y1 + gap)
        return x0 > self.x0 - 0.01 and x1 < self.x1 + 0.01 and y0 > -0.01 and y1 < self.deep + 0.01 and not any(spot.intersection(q).area > 1e-4 for q in self.busy)

    def box(self, mat, x0, y0, z0, x1, y1, z1, solid=False, faces="fklrt"):
        self.f.box(SOLID if mat == "x" else "i_" + mat, x0, z0, -WALL - y1, x1, z1, -WALL - y0, faces, "WOOD_SOLID_MEDIUM" if solid else None)

    def face(self, mat, x0, z0, x1, z1, y, uv=None):
        """Upright picture that looks towards the street."""
        self.f.front("i_" + mat, x0, z0, x1, z1, -WALL - y, uv)

    def picture(self, mat, side, a, z0, b, z1, uv, off=0.02):
        """Picture on a wall: side l, r or k (the back), from a to b along it."""
        d = lambda y: -WALL - y
        if side == "k":
            self.face(mat, a, z0, b, z1, self.deep - off, uv)
        elif side == "l":
            x = self.x0 + off
            self.f.quad("i_" + mat, (x, z0, d(a)), (x, z0, d(b)), (x, z1, d(b)), (x, z1, d(a)), uv)
        else:
            x = self.x1 - off
            self.f.quad("i_" + mat, (x, z0, d(b)), (x, z0, d(a)), (x, z1, d(a)), (x, z1, d(b)), uv)


def draw(sink: Sink, plan: Plan, r: Room, town=None) -> None:
    layout, floor, wall, stock = KINDS[r.use]
    n = Inside(sink, plan, r)
    f, d1, h = n.f, -WALL - r.deep, n.high
    x0, x1 = n.x0, n.x1
    f.quad("i_floor_" + floor, (x0, 0, -WALL), (x1, 0, -WALL), (x1, 0, d1), (x0, 0, d1), None, "CONCRETE")
    f.quad("i_ceiling", (x1, h, -WALL), (x0, h, -WALL), (x0, h, d1), (x1, h, d1), None, "CONCRETE")
    paint = "i_wall_" + wall
    f.front(paint, x0, 0, x1, h, d1, None, "CONCRETE")
    f.quad(paint, (x0, 0, -WALL), (x0, 0, d1), (x0, h, d1), (x0, h, -WALL), None, "CONCRETE")
    f.quad(paint, (x1, 0, d1), (x1, 0, -WALL), (x1, h, -WALL), (x1, h, d1), None, "CONCRETE")
    lift = r.floor                                           # openings are measured from the floor of the building
    gaps = unary_union([box(r.door[0], -1, r.door[1], r.door[2] - lift), *(box(p.s0, p.z0 - lift, p.s1, p.z1 - lift) for p in r.panes)])
    left = box(x0, 0, x1, h).difference(gaps)
    for part in getattr(left, "geoms", [left]):              # the front wall, seen from inside
        xy, tris = triangulate(part)
        sink.meshes.append((paint, None, [f.at(s, z, -WALL) for s, z in xy], xy * (1, -1), tris[:, ::-1]))
    for y, s0, s1, side in ((d1, x0, x1, 0), (0, 0, 0, 1), (0, 0, 0, 2)):       # skirting
        if side == 0:
            f.box("i_c_darkwood", s0, 0, y, s1, 0.1, y + 0.02, "ft")
        else:
            x = x0 if side == 1 else x1 - 0.02
            f.box("i_c_darkwood", x, 0, d1, x + 0.02, 0.1, -WALL, "lrt")
    s0, s1, top = r.door                                     # the door stands open
    f.quad("i_door", (s0 + 0.03, 0.02, -WALL), (s0 + 0.03, 0.02, -WALL - 0.95), (s0 + 0.03, min(top - lift, 2.4), -WALL - 0.95), (s0 + 0.03, min(top - lift, 2.4), -WALL), (0, 0, 1, 1))
    f.quad("i_door", (s0 + 0.0, 0.02, -WALL - 0.95), (s0 + 0.0, 0.02, -WALL), (s0 + 0.0, min(top - lift, 2.4), -WALL), (s0 + 0.0, min(top - lift, 2.4), -WALL - 0.95), (0, 0, 1, 1))
    nx, ny = max(1, round((x1 - x0) / 3.2)), max(1, round(r.deep / 3.2))
    for i in range(nx):
        for j in range(ny):
            x, y = x0 + (x1 - x0) * (i + 0.5) / nx, r.deep * (j + 0.5) / ny
            n.box("lamp", x - 0.6, y - 0.15, h - 0.07, x + 0.6, y + 0.15, h - 0.01, faces="fklrb")
    LAYOUTS[layout](n, stock)
    _browsers(n)
    r.people = people.fill(r.use, n.spots, n.place, town, r.seed) if town else []


def _browsers(n: Inside, most=5) -> None:
    """Places in front of the furniture where a visitor may stand, away from the door."""
    things = unary_union(n.busy[1:])
    if things.is_empty or KINDS[n.r.use][0] not in ("shop", "clothes", "library", "gallery", "laundry"):      # nobody stares at people who eat
        return
    rnd = np.random.default_rng((n.r.seed, 5))
    n.keep(n.door - 0.6, 0, n.door + 0.6, min(2.6, n.deep * 0.6))
    for x, y in rnd.uniform((n.x0 + 0.35, 0.5), (n.x1 - 0.35, n.back - 0.35), (80, 2)):
        here = Point(x, y)
        d = things.distance(here)
        if 0.3 < d < 0.75:
            q = nearest_points(things, here)[0]
            most -= n.stand("browse", x, y, ((q.x - x) / d, (q.y - y) / d))
        if not most:
            return


# ---------------------------------------------------------------- furniture

def _shelf(n: Inside, stock, side, a, b, high=2.1):
    """Shelves along a wall, full of goods."""
    deep, uv = 0.42, STOCK.index(stock)
    count = max(1, round((b - a) / 1.3))
    for i in range(count):
        p, q = a + (b - a) * i / count, a + (b - a) * (i + 1) / count
        spot = {"l": (n.x0, p, n.x0 + deep, q), "r": (n.x1 - deep, p, n.x1, q), "k": (p, n.deep - deep, q, n.deep)}[side]
        if not n.free(*spot):
            continue
        n.keep(*spot)
        n.box("c_wood", spot[0], spot[1], 0, spot[2], spot[3], high, True, "lrtfk")
        n.picture("stock", side, p + 0.03, 0.12, q - 0.03, high - 0.04, cell_of(uv, int(n.rnd.integers(2))), deep + 0.012)


def _island(n: Inside, stock, x0, y0, y1, high=1.45):
    """Free-standing shelf with goods on both sides."""
    if y1 - y0 < 1.2 or not n.free(x0, y0, x0 + 0.8, y1, 0.75):
        return
    n.keep(x0, y0, x0 + 0.8, y1)
    n.box("c_white", x0, y0, 0, x0 + 0.8, y1, high, True)
    d = lambda y: -WALL - y
    for k in range(max(1, round((y1 - y0) / 1.3))):
        m = max(1, round((y1 - y0) / 1.3))
        a, b = y0 + (y1 - y0) * k / m + 0.03, y0 + (y1 - y0) * (k + 1) / m - 0.03
        uv = cell_of(STOCK.index(stock), int(n.rnd.integers(2)))
        n.f.quad("i_stock", (x0 + 0.81, 0.1, d(a)), (x0 + 0.81, 0.1, d(b)), (x0 + 0.81, high - 0.04, d(b)), (x0 + 0.81, high - 0.04, d(a)), uv)
        n.f.quad("i_stock", (x0 - 0.01, 0.1, d(b)), (x0 - 0.01, 0.1, d(a)), (x0 - 0.01, high - 0.04, d(a)), (x0 - 0.01, high - 0.04, d(b)), uv)


def _counter(n: Inside, x0, x1, y, till=True, body="c_wood", deep=0.7, high=1.02):
    if not n.free(x0, y, x1, y + deep):
        return False
    n.keep(x0, y, x1, y + deep + 0.9)                        # room for whoever works there
    if x1 - x0 > 0.5 * (n.x1 - n.x0):
        n.back = y
    n.box(body, x0, y, 0, x1, y + deep, high - 0.05, True)
    n.box("c_dark", x0 - 0.04, y - 0.05, high - 0.05, x1 + 0.04, y + deep + 0.03, high, faces="fklrtb")
    if till:
        x = x0 + (x1 - x0) * 0.3
        n.box("c_black", x - 0.2, y + 0.2, high, x + 0.2, y + 0.55, high + 0.12)
        n.box("screen", x - 0.17, y + 0.36, high + 0.14, x + 0.17, y + 0.4, high + 0.42)
        if y + deep + 0.65 < n.deep:                         # behind the till, and in front of it
            n.spot("staff", x + 0.35, y + deep + 0.38, (0, -1))
            if x1 - x0 > 4:
                n.spot("staff", x1 - 0.8, y + deep + 0.38, (0, -1))
        n.stand("queue", x + 0.2, y - 0.45, (0, 1))
    return True


def _seat(n: Inside, x, y, tone="c_darkwood", back=None):
    """Chair; `back` is the direction of its backrest (dx, dy)."""
    n.box(tone, x - 0.21, y - 0.21, 0.42, x + 0.21, y + 0.21, 0.48, faces="fklrtb")
    for i in (-1, 1):
        for j in (-1, 1):
            n.box("c_dark", x + i * 0.18 - 0.02, y + j * 0.18 - 0.02, 0, x + i * 0.18 + 0.02, y + j * 0.18 + 0.02, 0.42, faces="fklr")
    if back:
        bx, by = back
        n.spot("chair", x, y, (-bx, -by), 0.48)
        cx, cy = x + bx * 0.2, y + by * 0.2
        ex, ey = (0.02, 0.21) if bx else (0.21, 0.02)
        n.box(tone, cx - ex, cy - ey, 0.48, cx + ex, cy + ey, 0.92)


def _table(n: Inside, x, y, tone="c_wood"):
    if not n.free(x - 0.4, y - 0.95, x + 0.4, y + 0.95, 0.2):
        return
    n.keep(x - 0.4, y - 0.95, x + 0.4, y + 0.95)
    n.box(tone, x - 0.4, y - 0.4, 0.71, x + 0.4, y + 0.4, 0.76, True, "fklrtb")
    n.box("c_dark", x - 0.05, y - 0.05, 0.03, x + 0.05, y + 0.05, 0.71, True, "fklr")
    n.box("c_dark", x - 0.25, y - 0.25, 0, x + 0.25, y + 0.25, 0.03)
    _seat(n, x, y - 0.66, back=(0, -1))
    _seat(n, x, y + 0.66, back=(0, 1))
    n.box("c_white", x - 0.08, y - 0.2, 0.76, x + 0.02, y - 0.1, 0.85)
    n.box("c_red", x + 0.1, y + 0.02, 0.76, x + 0.16, y + 0.08, 0.92)


def _bench(n: Inside, side, a, b, tone="c_dark"):
    """Row of seats along a wall."""
    spot = {"l": (n.x0, a, n.x0 + 0.55, b), "r": (n.x1 - 0.55, a, n.x1, b), "k": (a, n.deep - 0.55, b, n.deep)}[side]
    if b - a < 1 or not n.free(*spot):
        return
    n.keep(*spot)
    x0, y0, x1, y1 = spot
    n.box(tone, x0 + 0.03, y0, 0.3, x1 - 0.03, y1, 0.46, True, "fklrtb")
    n.box("c_steel", x0 + 0.1, y0 + 0.1, 0, x1 - 0.1, y1 - 0.1, 0.3, faces="fklr")
    p = {"l": (x0 + 0.02, y0, x0 + 0.1, y1), "r": (x1 - 0.1, y0, x1 - 0.02, y1), "k": (x0, y1 - 0.1, x1, y1 - 0.02)}[side]
    n.box(tone, p[0], p[1], 0.46, p[2], p[3], 0.92)
    look, seats = {"l": (1, 0), "r": (-1, 0), "k": (0, -1)}[side], int((b - a) / 0.75)
    for i in range(seats):
        m = a + (b - a) * (i + 0.5) / seats
        n.spot("bench", *{"l": (x0 + 0.3, m), "r": (x1 - 0.3, m), "k": (m, y0 + 0.25)}[side], look, 0.46)


def _art(n: Inside, side, a, b, z=1.45, wide=0.8):
    """Framed pictures and notices where the wall is free."""
    count = int((b - a) / (wide + 0.7))
    for i in range(count):
        m = a + (b - a) * (i + 0.5) / count
        spot = {"l": (n.x0, m - wide / 2, n.x0 + 0.3, m + wide / 2), "r": (n.x1 - 0.3, m - wide / 2, n.x1, m + wide / 2), "k": (m - wide / 2, n.deep - 0.3, m + wide / 2, n.deep)}[side]
        if n.free(*spot):
            n.picture("art", side, m - wide / 2, z, m + wide / 2, z + wide * 0.75, _atlas(int(n.rnd.integers(8)), 4, 2))


def _plant(n: Inside, x, y):
    if n.free(x - 0.25, y - 0.25, x + 0.25, y + 0.25):
        n.keep(x - 0.25, y - 0.25, x + 0.25, y + 0.25)
        n.box("c_red", x - 0.17, y - 0.17, 0, x + 0.17, y + 0.17, 0.36, True)
        for k, (r, z0, z1) in enumerate(((0.24, 0.4, 0.8), (0.3, 0.75, 1.1), (0.18, 1.1, 1.4))):
            n.box("leaf", x - r, y - r * 0.8, z0, x + r * 0.9, y + r, z1, faces="fklrtb")


# ---------------------------------------------------------------- layouts

def _back_counter(n: Inside, stock, body="c_wood", till=True):
    """Counter across the back with shelves behind it. Returns how much depth is left in front."""
    if n.deep < 4.4:                                         # no room for staff behind: along one side instead
        side = n.x0 if n.door > (n.x0 + n.x1) / 2 else n.x1
        a, b = (side, side + 1.6) if side == n.x0 else (side - 1.6, side)
        _counter(n, a + 0.02, b - 0.02, n.deep - 1.6, till, body)
        _shelf(n, stock, "k", n.x0, n.x1)
        return n.deep - 1.7
    y = n.deep - 2.0
    gap = 0.85
    _shelf(n, stock, "k", n.x0, n.x1)
    _counter(n, n.x0 + gap, n.x1 - 0.02, y, till, body)
    return y - 0.1


def _shop(n: Inside, stock):
    y = _back_counter(n, stock)
    _shelf(n, stock, "l", 0.3, y - 0.2)
    _shelf(n, stock, "r", 0.3, y - 0.2)
    for x in np.arange(n.x0 + 1.5, n.x1 - 2.2, 2.1):
        _island(n, stock, x, 1.9, y - 1.0)
    _plant(n, n.x0 + 0.35, 0.35)


def _clothes(n: Inside, stock):
    y = _back_counter(n, stock)
    _shelf(n, stock, "l", 0.3, y - 0.2)
    colours = ("c_red", "c_blue", "c_green", "c_cream", "c_white", "c_black", "c_grey", "c_bronze")
    for x in np.arange(n.x0 + 1.6, n.x1 - 0.7, 1.7):         # rails
        for y0 in np.arange(1.9, y - 1.6, 2.2):
            if not n.free(x - 0.3, y0, x + 0.3, y0 + 1.4, 0.35):
                continue
            n.keep(x - 0.3, y0, x + 0.3, y0 + 1.4)
            n.box("c_steel", x - 0.02, y0, 1.38, x + 0.02, y0 + 1.4, 1.42, True, "fklrtb")
            for e in (y0, y0 + 1.36):
                n.box("c_steel", x - 0.02, e, 0, x + 0.02, e + 0.04, 1.4, faces="fklr")
            for k in range(9):
                p = y0 + 0.1 + k * 0.135
                n.box(colours[n.rnd.integers(8)], x - 0.24, p, 1.38 - n.rnd.uniform(0.65, 1.0), x + 0.24, p + 0.07, 1.36, faces="fklrtb")
    if n.free(n.x1 - 0.1, 0.6, n.x1, 1.5):
        n.picture("mirror", "r", 0.6, 0.2, 1.4, 2.0, (0, 0, 1, 1))


def _barber(n: Inside, stock):
    """Chairs in front of mirrors on one side, waiting seats on the other."""
    side = "l" if n.door > (n.x0 + n.x1) / 2 else "r"
    x, s = (n.x0, 1) if side == "l" else (n.x1, -1)
    count = max(1, int((n.deep - 1.0) / 1.7))
    for k in range(count):
        y = 0.6 + (n.deep - 1.0) * (k + 0.5) / count
        a, b = sorted((x, x + s * 0.4))
        c = x + s * 1.35
        if not n.free(min(a, c - 0.45), y - 0.5, max(b, c + 0.45), y + 0.5):
            continue
        n.keep(min(a, c - 0.45), y - 0.5, max(b, c + 0.45), y + 0.5)
        n.box("c_wood", a, y - 0.55, 0.78, b, y + 0.55, 0.86, True, "fklrtb")
        n.picture("mirror", side, y - 0.45, 0.95, y + 0.45, 2.05, (0, 0, 1, 1), 0.03)
        for q, tone in ((-0.4, "c_blue"), (-0.28, "c_white"), (0.32, "c_red"), (0.42, "c_green")):
            m = x + s * 0.2
            n.box(tone, m - 0.03, y + q - 0.03, 0.86, m + 0.03, y + q + 0.03, 1.06)
        n.box("c_steel", c - 0.24, y - 0.24, 0, c + 0.24, y + 0.24, 0.05)
        n.box("c_steel", c - 0.06, y - 0.06, 0.05, c + 0.06, y + 0.06, 0.45, True)
        n.box("c_black", c - 0.29, y - 0.29, 0.45, c + 0.29, y + 0.29, 0.6, True, "fklrtb")
        p, q = sorted((c + s * 0.2, c + s * 0.32))
        n.box("c_black", p, y - 0.27, 0.6, q, y + 0.27, 1.25, faces="fklrt")
        n.box("c_black", p, y - 0.14, 1.27, q, y + 0.14, 1.45, faces="fklrtb")
        for e in (-0.31, 0.25):
            n.box("c_steel", c - 0.22, y + e, 0.74, c + 0.2, y + e + 0.06, 0.79, faces="fklrtb")
        if n.stand("cutter", c + s * 0.78, y + 0.12, (-s, 0)):
            n.spot("cut", c, y, (-s, 0), 0.6)
    other = "r" if side == "l" else "l"
    _bench(n, other, n.deep * 0.25, n.deep * 0.65)
    _shelf(n, stock, other, n.deep * 0.68, n.deep)
    _art(n, "k", n.x0 + 0.3, n.x1 - 0.3)


def _cafe(n: Inside, stock):
    y = _back_counter(n, stock)
    for x in np.arange(n.x0 + 0.75, n.x1 - 0.5, 1.75):
        for q in np.arange(1.15, y - 1.0, 2.35):
            _table(n, x, q)
    _art(n, "l", 0.5, y)
    _art(n, "r", 0.5, y)


def _bar(n: Inside, stock):
    y = _back_counter(n, stock, "c_darkwood")
    for x in np.arange(n.x0 + 1.3, n.x1 - 0.3, 0.85):
        if n.deep >= 4.4 and n.free(x - 0.18, y - 0.45, x + 0.18, y - 0.1):
            n.box("c_steel", x - 0.03, y - 0.33, 0, x + 0.03, y - 0.27, 0.72, faces="fklr")
            n.box("c_red", x - 0.18, y - 0.48, 0.72, x + 0.18, y - 0.12, 0.8, True, "fklrtb")
            n.spot("stool", x, y - 0.3, (0, 1), 0.8)
    n.keep(n.x0, y - 0.6, n.x1, y)
    for x in np.arange(n.x0 + 0.75, n.x1 - 0.5, 1.9):
        for q in np.arange(1.15, y - 1.4, 2.4):
            _table(n, x, q, "c_darkwood")
    _art(n, "l", 0.5, y)
    _art(n, "r", 0.5, y)


def _station(n: Inside, stock):
    """Public desk with waiting seats; police stations have a cell behind it."""
    y = n.deep * (0.5 if n.deep > 6 else 0.62)
    _counter(n, n.x0 + 0.95, n.x1 - 0.02, y, True, "c_blue" if n.r.use == "police" else "c_wood", 0.75, 1.1)
    if n.r.use == "police" and n.deep - y > 2.6 and n.x1 - n.x0 > 4:
        a, b, c = n.x1 - min(3.0, (n.x1 - n.x0) * 0.5), n.x1, n.deep - 1.8
        n.keep(a, c, b, n.deep)
        for x in np.arange(a, b, 0.14):
            n.box("c_steel", x, c, 0, x + 0.03, c + 0.03, 2.4, faces="fklr")
        for q in np.arange(c, n.deep, 0.14):
            n.box("c_steel", a, q, 0, a + 0.03, q + 0.03, 2.4, faces="fklr")
        n.box("c_steel", a, c, 2.4, b, c + 0.05, 2.46, True, "fklrtb")
        n.box("x", a, c, 0, b, c + 0.05, 2.4, True, "fk")
        n.box("x", a, c, 0, a + 0.05, n.deep, 2.4, True, "lr")
        n.box("c_grey", b - 0.75, c + 0.2, 0.35, b - 0.02, n.deep - 0.1, 0.5, True, "fklrtb")
        n.spot("cell", b - 0.45, (c + n.deep) / 2, (-1, 0), 0.5)
    _shelf(n, stock, "k", n.x0 + 0.2, n.x1 - 0.2)
    _bench(n, "l", 0.6, min(y - 0.3, 3.2))
    _bench(n, "r", 0.6, min(y - 0.3, 3.2))
    _art(n, "l", 0.4, n.deep)
    _art(n, "r", 0.4, n.deep)
    _plant(n, n.x0 + 0.35, n.deep - 0.8)


def _clinic(n: Inside, stock):
    _counter(n, n.x0 + 0.02, n.x0 + min(2.4, (n.x1 - n.x0) * 0.45), n.deep * 0.45, True, "c_white")
    x, y = n.x1 - 1.0, n.deep - 1.2
    if n.free(x - 1.1, y - 0.4, x + 0.9, y + 0.4):           # a bed
        n.keep(x - 1.1, y - 0.4, x + 0.9, y + 0.4)
        n.box("c_steel", x - 1.0, y - 0.35, 0, x + 0.85, y + 0.35, 0.5, True, "fklr")
        n.box("c_white", x - 1.05, y - 0.4, 0.5, x + 0.9, y + 0.4, 0.68, True, "fklrtb")
        n.box("c_frost", x + 0.45, y - 0.3, 0.68, x + 0.85, y + 0.3, 0.78)
    _shelf(n, stock, "k", n.x0, n.x1)
    _bench(n, "r", 0.5, n.deep * 0.55)
    _bench(n, "l", 0.5, n.deep * 0.4)
    _art(n, "l", 0.4, n.deep)
    _art(n, "r", 0.4, n.deep)


def _library(n: Inside, stock):
    _counter(n, n.x1 - 1.9, n.x1 - 0.02, 1.9 if n.door < n.x1 - 2.6 else n.deep - 1.7)
    _shelf(n, stock, "k", n.x0, n.x1, 2.3)
    _shelf(n, stock, "l", 0.3, n.deep - 0.5, 2.3)
    _shelf(n, stock, "r", 0.3, n.deep - 0.5, 2.3)
    for x in np.arange(n.x0 + 1.5, n.x1 - 1.4, 1.95):
        _island(n, stock, x, max(2.2, n.deep * 0.45), n.deep - 1.4, 1.8)
    _table(n, (n.x0 + n.x1) / 2, 2.6)


def _laundry(n: Inside, stock):
    for side in "lr":
        count = int((n.deep - 0.6) / 0.72)
        for k in range(count):
            a = 0.4 + k * 0.72
            spot = (n.x0, a, n.x0 + 0.65, a + 0.68) if side == "l" else (n.x1 - 0.65, a, n.x1, a + 0.68)
            if n.free(*spot):
                n.keep(*spot)
                n.box("c_white", spot[0], a, 0, spot[2], a + 0.68, 1.05, True)
                n.picture("washer", side, a + 0.02, 0.03, a + 0.66, 1.02, (0, 0, 1, 1), 0.66)
    _bench(n, "k", n.x0 + 0.9, n.x1 - 0.9)


def _keeper(n: Inside):
    """Whoever looks after a room without a counter stands beside the door."""
    for x, look in ((n.door + 1.2, (-0.6, 0.8)), (n.door - 1.2, (0.6, 0.8)), (n.x1 - 0.4, (-1, 0)), (n.x0 + 0.4, (1, 0))):
        if any(n.stand("staff", x, y, look) for y in (0.5, 1.2, 1.9)):
            return


def _gym(n: Inside, stock):
    _keeper(n)
    n.picture("mirror", "k", n.x0 + 0.3, 0.3, n.x1 - 0.3, 2.2, (0, 0, 1, 1))
    for x in np.arange(n.x0 + 0.9, n.x1 - 0.6, 1.7):
        for y in np.arange(2.2, n.deep - 1.2, 2.3):
            if n.free(x - 0.7, y - 0.7, x + 0.7, y + 0.7):
                n.keep(x - 0.7, y - 0.7, x + 0.7, y + 0.7)
                n.box("c_black", x - 0.15, y - 0.6, 0.38, x + 0.15, y + 0.6, 0.48, True, "fklrtb")
                n.box("c_steel", x - 0.05, y - 0.5, 0, x + 0.05, y + 0.5, 0.38, faces="fklr")
                for e in (-0.45, 0.41):
                    n.box("c_steel", x + e, y + 0.45, 0, x + e + 0.04, y + 0.49, 1.05, faces="fklrt")
                n.box("c_steel", x - 0.68, y + 0.45, 1.05, x + 0.68, y + 0.48, 1.08, faces="fklrtb")
                for e in (-0.66, 0.58):
                    n.box("c_black", x + e, y + 0.27, 0.87, x + e + 0.08, y + 0.66, 1.26, faces="fklrtb")
                n.stand("train", x, y - 1.05, (0, 1))
    _bench(n, "l", 0.5, 1.7)


def _gallery(n: Inside, stock):
    _keeper(n)
    for side, b in (("l", n.deep), ("r", n.deep), ("k", n.x1 - 0.4)):
        _art(n, side, 0.4 if side != "k" else n.x0 + 0.4, b, 1.2, 1.3)
    for x in np.arange(n.x0 + 1.6, n.x1 - 1.0, 2.6):
        for y in np.arange(2.4, n.deep - 1.2, 2.6):
            if n.free(x - 0.3, y - 0.3, x + 0.3, y + 0.3, 0.5):
                n.keep(x - 0.3, y - 0.3, x + 0.3, y + 0.3)
                n.box("c_white", x - 0.25, y - 0.25, 0, x + 0.25, y + 0.25, 1.0, True)
                tone = ("c_bronze", "c_stone", "c_dark")[n.rnd.integers(3)]
                n.box(tone, x - 0.12, y - 0.1, 1.0, x + 0.12, y + 0.1, 1.3)
                n.box(tone, x - 0.07, y - 0.07, 1.3, x + 0.07, y + 0.07, 1.5)


LAYOUTS = {"shop": _shop, "clothes": _clothes, "barber": _barber, "cafe": _cafe, "bar": _bar, "station": _station, "clinic": _clinic, "library": _library,
           "laundry": _laundry, "gym": _gym, "gallery": _gallery}


# ---------------------------------------------------------------- light and pictures

def lamps(w, origin) -> list[str]:
    """Lines for the plugin, which lights the rooms near the player: position of the lamp and how far it reaches."""
    out = []
    for plan in w.building_plans[1]:
        for r in plan.rooms:
            f, high = Frame(Sink(), r.edge.a, r.edge.b, plan.z + r.floor), r.high - r.floor
            x, y, z = f.at((r.x0 + r.x1) / 2, high - 0.5, -WALL - r.deep / 2)
            reach = max(r.x1 - r.x0, r.deep) / 2 + 2.5
            out.append(f"room {x + origin[0]:.2f} {y + origin[1]:.2f} {z:.2f} {reach:.1f}")
    return out


def light(meshes) -> None:
    """Vertex colours inside: a little daylight, much lamp light. Runs after `look.shade`, which paints everything as if outside."""
    for mb in meshes:
        for (mat, collide), items in (mb.parts.items() if mb is not None else ()):
            if mat.startswith("i_"):
                sky, lamp = (1.0, 1.0) if mat == "i_lamp" else (SKY, INDOOR)
                for k, (pos, uv, nrm, _, tris) in enumerate(items):
                    s = np.where(nrm[:, 2] < -0.5, sky * 0.8, sky)
                    items[k] = (pos, uv, nrm, np.column_stack((s, np.full(len(pos), lamp), np.full(len(pos), 0.47), np.ones(len(pos)))), tris)


STOCK = ("food", "bottles", "books", "clothes", "boxes", "bread", "tools", "screens", "plants")


def _atlas(k, cols, rows):
    e = 0.004
    return (k % cols) / cols + e, (k // cols) / rows + e, (k % cols + 1) / cols - e, (k // cols + 1) / rows - e


def cell_of(kind: int, variant: int):
    return _atlas(kind * 2 + variant, 6, 3)


def _goods(kind: str, r, size=170):
    """Four shelves of goods as seen from the front."""
    img = Image.new("RGB", (size, size), (74, 62, 52) if kind not in ("boxes", "screens") else (170, 170, 166))
    d = ImageDraw.Draw(img)
    bright = ((186, 52, 44), (214, 160, 52), (56, 104, 152), (72, 128, 74), (222, 216, 200), (128, 70, 110), (206, 108, 48))
    step = size // 4
    tone = lambda c, k=0.25: tuple(int(np.clip(v * (1 + r.uniform(-k, k)), 0, 255)) for v in c)
    for row in range(4):
        base, x = (row + 1) * step - 5, 3
        while x < size - 6:
            if kind == "food":
                w, h, c = r.integers(9, 18), r.integers(17, 31), tone(bright[r.integers(7)])
            elif kind == "bottles":
                w, h, c = 8, r.integers(24, 32), tone(((58, 88, 52), (92, 56, 34), (150, 120, 60), (170, 184, 180), (110, 30, 34))[r.integers(5)])
            elif kind == "books":
                w, h, c = r.integers(4, 9), r.integers(24, 34), tone(((120, 44, 40), (46, 66, 98), (62, 84, 60), (168, 146, 106), (72, 58, 50), (196, 186, 160))[r.integers(6)])
            elif kind == "clothes":
                w, h, c = 24, r.integers(12, 24), tone(((64, 78, 104), (150, 146, 138), (120, 48, 48), (206, 200, 186), (52, 52, 56), (96, 112, 84))[r.integers(6)])
            elif kind == "boxes":
                w, h, c = r.integers(10, 20), r.integers(12, 26), tone(((224, 224, 220), (180, 204, 216), (214, 190, 170), (150, 182, 160))[r.integers(4)], 0.1)
            elif kind == "bread":
                w, h, c = r.integers(14, 26), r.integers(9, 15), tone(((188, 128, 66), (208, 156, 92), (160, 98, 50))[r.integers(3)], 0.15)
            elif kind == "tools":
                w, h, c = r.integers(6, 22), r.integers(14, 30), tone(((200, 150, 40), (150, 40, 36), (96, 100, 104), (50, 54, 60))[r.integers(4)])
            elif kind == "screens":
                w, h, c = 38, 27, (24, 26, 30)
            else:
                w, h, c = r.integers(14, 22), r.integers(18, 32), tone(((70, 118, 56), (96, 140, 70), (54, 92, 50))[r.integers(3)])
            w, h = int(w), int(h)
            d.rectangle((x, base - h, min(x + w - 2, size - 4), base), fill=c)
            if kind == "bottles":
                d.rectangle((x, base - h, x + 1, base - h * 2 // 3), fill=(74, 62, 52))
                d.rectangle((x + 5, base - h, x + 6, base - h * 2 // 3), fill=(74, 62, 52))
                d.rectangle((x, base - h // 2, x + 6, base - h // 4), fill=tone((210, 200, 176)))
            elif kind in ("food", "boxes"):
                d.rectangle((x + 2, base - h * 2 // 3, max(x + w - 5, x + 2), base - h // 3), fill=tone((226, 220, 206), 0.1))
            elif kind == "clothes":
                for q in range(base - h, base, 5):
                    d.line((x, q, x + w - 2, q), fill=tuple(int(v * 0.72) for v in c))
            elif kind == "screens":
                d.rectangle((x + 2, base - h + 2, x + w - 5, base - 4), fill=tone(((60, 110, 160), (120, 80, 140), (80, 130, 96))[r.integers(3)]))
            elif kind == "plants":
                for _ in range(3):
                    q = int(x + r.integers(0, w))
                    d.ellipse((q - 3, base - h - 3, q + 3, base - h + 3), fill=tone(((206, 60, 70), (226, 186, 60), (220, 210, 214), (170, 90, 160))[r.integers(4)]))
            x += w
        d.rectangle((0, base + 1, size, base + 4), fill=(126, 92, 62) if kind not in ("boxes", "screens") else (206, 206, 202))
    return np.asarray(img)


def _tiles(r, colours, n, size=256, joint=(150, 146, 138), wide=2):
    out = np.empty((size, size, 3))
    s = size // n
    for i in range(n):
        for j in range(n):
            out[i * s:(i + 1) * s, j * s:(j + 1) * s] = np.array(colours[(i + j) % len(colours)]) * r.uniform(0.95, 1.04)
    for k in range(n):
        out[k * s:k * s + wide] = joint
        out[:, k * s:k * s + wide] = joint
    return out


def texture(name: str) -> np.ndarray:
    """Picture for any "i_" material."""
    r, key = rng_for(name), name[2:]
    if key.startswith("c_"):
        img = np.asarray(TRIMS[key[2:]], float) * (1 + 0.012 * r.standard_normal((64, 64, 1)))
    elif key.startswith("wall_"):
        c = {"white": (214, 212, 204), "cream": (214, 200, 168), "blue": (160, 176, 190), "green": (120, 142, 116), "red": (150, 82, 70)}[key[5:]]
        img = np.asarray(c, float) * (1 + 0.02 * r.standard_normal((128, 128, 1)))
    elif key == "floor_tile":
        img = _tiles(r, ((198, 194, 184), (192, 188, 178)), 2)
    elif key == "floor_check":
        img = _tiles(r, ((206, 202, 192), (60, 60, 62)), 4, joint=(96, 94, 92), wide=1)
    elif key == "floor_carpet":
        img = np.asarray((104, 96, 98), float) * (1 + 0.08 * r.standard_normal((256, 256, 1)))
    elif key == "floor_wood":
        img = np.empty((256, 256, 3))
        for i in range(8):
            cut = int(r.integers(256))
            for a, b in ((0, cut), (cut, 256)):
                img[i * 32:(i + 1) * 32, a:b] = np.array((150, 108, 70)) * r.uniform(0.84, 1.1)
            img[i * 32:(i + 1) * 32, cut:cut + 2] *= 0.6
            img[i * 32:i * 32 + 1] = (84, 58, 38)
        img *= 1 + 0.05 * r.standard_normal((256, 1, 1))
    elif key == "ceiling":
        img = _tiles(r, ((206, 206, 200),), 2, joint=(160, 160, 156))
    elif key == "lamp":
        img = np.full((16, 16, 3), 252.0)
    elif key == "leaf":
        img = np.asarray((72, 108, 56), float) * (1 + 0.25 * r.standard_normal((32, 32, 1)))
    elif key == "screen":
        img = np.full((32, 32, 3), (70, 118, 160), float)
        img[4:28:4, 4:20] = 210
    elif key == "mirror":
        y, x = np.mgrid[0:128, 0:128] / 128
        img = np.asarray((168, 184, 190), float) * (0.92 + 0.2 * (np.abs((x + y * 0.6) % 0.8 - 0.4) < 0.09))[..., None]
        img[[0, 1, 2, -1, -2, -3]] = img[:, [0, 1, 2, -1, -2, -3]] = (110, 92, 70)
    elif key == "door":
        img = np.full((128, 64, 3), (62, 60, 58), float)
        img[8:112, 8:56] = (150, 170, 176)
        img[60:64, 6:26] = (190, 180, 150)
    elif key == "washer":
        pic = Image.new("RGB", (128, 192), (222, 222, 218))
        d = ImageDraw.Draw(pic)
        d.rectangle((6, 8, 121, 36), fill=(188, 192, 196))
        d.ellipse((84, 12, 104, 32), fill=(90, 94, 98))
        d.ellipse((18, 62, 110, 154), fill=(150, 156, 160))
        d.ellipse((30, 74, 98, 142), fill=(52, 66, 78))
        img = np.asarray(pic)
    elif key == "stock":
        img = np.vstack([np.hstack([_goods(STOCK[(row * 6 + c) // 2], r) for c in range(6)]) for row in range(3)])
        img = np.asarray(Image.fromarray(img).resize((1024, 512), Image.LANCZOS))
    elif key == "art":
        img = np.vstack([np.hstack([_painting(r) for _ in range(4)]) for _ in range(2)])
    else:
        raise KeyError(name)
    return np.clip(img, 0, 255).astype(np.uint8)


def _painting(r, h=128, w=128):
    pic = Image.new("RGB", (w, h), (92, 70, 48))
    d = ImageDraw.Draw(pic)
    sky, land = [tuple(int(v) for v in r.integers(a, b, 3)) for a, b in ((140, 220), (50, 150))]
    d.rectangle((7, 7, w - 8, h - 8), fill=sky)
    line = int(r.integers(50, 90))
    d.rectangle((7, line, w - 8, h - 8), fill=land)
    for _ in range(5):
        x, y, s = int(r.integers(14, w - 34)), int(r.integers(line - 24, h - 36)), int(r.integers(8, 24))
        d.polygon([(x, y + s), (x + s // 2, y), (x + s, y + s)], fill=tuple(int(v) for v in r.integers(40, 220, 3)))
    return np.asarray(pic)


def glass(r=None) -> np.ndarray:
    """Shop window one can look through."""
    img = np.zeros((64, 64, 4), np.uint8)
    img[..., :3], img[..., 3] = (176, 200, 206), 26
    y, x = np.mgrid[0:64, 0:64]
    img[(x + y) % 64 < 9, 3] = 52
    return img
