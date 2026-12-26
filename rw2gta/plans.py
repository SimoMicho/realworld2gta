"""Decides the shape of every building: outline, storeys, massing, roof and what each wall faces."""
from __future__ import annotations

import dataclasses
import math
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from . import retail, roofs, supports
from .shapes import offset_ok
from .styles import Look, region, seed, style
from .world import STREETS, Building, World

ATTIC = (1.15, 2.7)              # depth and height of a mansard storey
BASEMENT = 2.75
MAPPED_ROOFS = {"gabled": "gable", "hipped": "hip", "half_hipped": "halfhip", "gambrel": "gambrel", "skillion": "shed"}
HOMELY = ("house", "shed", "religious")


@dataclasses.dataclass
class Edge:
    """One wall seen from above. Heights are relative to the building's floor level."""
    a: np.ndarray
    b: np.ndarray
    ground: tuple[float, float]                              # lowest and highest ground along the wall
    street: float                                            # distance to the street it faces, inf if none; see also retail.face
    blank: float                                             # a neighbour covers the wall up to here
    convex: tuple[bool, bool] = (True, True)
    front: bool = False
    shops: list = dataclasses.field(default_factory=list)    # (metres along the wall, use) of the businesses behind it

    @property
    def length(self) -> float:
        return float(np.hypot(*(self.b - self.a)))


@dataclasses.dataclass
class Tier:
    """A storey range with its own outline."""
    rings: list[np.ndarray]
    edges: list[list[Edge]]
    levels: list[float]                                      # storey floors plus the top

    @property
    def top(self) -> float:
        return self.levels[-1]


@dataclasses.dataclass
class Plan:
    b: Building
    kind: str
    look: Look
    where: str
    seed: int
    z: float                                                 # floor level
    low: float                                               # lowest ground, relative to z
    tiers: list[Tier]
    wings: list[roofs.Wing]
    sheet: roofs.Sheet | None
    parapet: float
    raised: bool                                             # stands clear of the ground (min_height)
    crown: tuple[str, float] | None = None                   # dome, onion or pyramidal roof and its height
    attic: list[np.ndarray] | None = None                    # upper outline of a steep zinc storey on top
    door: float | None = None                                # entrance, metres along the front wall (set by `yards`)
    garage: tuple[float, float] | None = None                # middle and width of a garage door in the front wall
    posts: list = dataclasses.field(default_factory=list)    # pillars and stair cores below a raised building (supports.design)
    cores: list = dataclasses.field(default_factory=list)
    rooms: list = dataclasses.field(default_factory=list)    # rooms.Room: places one can walk into
    hall: bool = False                                       # shops in one high storey, see `retail`

    def basements(self, edge: Edge) -> int:
        """Storeys a slope exposes below the floor level on one side."""
        if self.raised or self.kind == "shed":
            return 0
        return max(0, int((0.2 - edge.ground[0]) / BASEMENT))

    def shops(self, edge: Edge) -> bool:
        """Shopfronts face the street, but not up a long flight of steps."""
        if self.raised or edge.length < 2.6 or edge.ground[1] > 1.6 or edge.ground[0] < -9:
            return False
        if self.kind == "commercial" and self.b.use != "garage":
            return edge.front or edge.street < 16
        return bool(edge.shops)

    def level_shops(self, edge: Edge) -> bool:
        """The same for the far version, which has shops only where the street is level with the floor."""
        return abs(sum(edge.ground)) < 2.6 and self.shops(edge)

    def units(self, edge: Edge) -> list[tuple[float, float, str]]:
        """Shop units along a wall: (start, end, use). Use is "" for a unit without a known business and "-" for a
        stretch of a house with flats that is no shop at all."""
        ln, shared = edge.length, self.rnd()
        usual = shared.uniform(6.0, 8.5)
        n = max(1, round(ln / usual))
        if self.b.use in ("supermarket", "cinema") or self.b.use == "fuel":
            n = max(1, round(ln / 30))
        cuts = retail.units(self, edge, usual) or [(ln * i / n, ln * (i + 1) / n) for i in range(n)]
        n = len(cuts)
        uses = ["" if self.kind == "commercial" else "-"] * n
        for s, use in sorted(edge.shops):
            free = [i for i in range(n) if uses[i] in ("", "-")]
            if not free:
                break
            uses[min(free, key=lambda i: abs(sum(cuts[i]) / 2 - s))] = use
        if self.b.use in ("supermarket", "cinema", "fuel") and not (self.hall and len(self.b.shops) >= retail.CENTRE) and (edge.front or not edge.shops):
            uses[n // 2] = "convenience" if self.b.use == "fuel" else self.b.use
        return [(a, b, use) for (a, b), use in zip(cuts, uses)]

    def rnd(self, salt=0) -> random.Random:
        return random.Random(self.seed * 31 + salt)


class Site:
    """Spatial lookups shared by all buildings of a world."""

    def __init__(self, w: World):
        self.w = w
        self.polys = [b.poly for b in w.buildings]
        self.base: dict[str, float] = {}                      # floor level shared by the parts of a building
        for b in w.buildings:
            if b.parent:
                x, y = np.asarray(b.poly.exterior.coords).T
                self.base[b.parent] = max(self.base.get(b.parent, -math.inf), float(np.max(w.height(x, y))) + 0.2)
        self.tree = shapely.STRtree(self.polys)
        self.lots = retail.Lots(w)
        self.levels = {id(w.buildings[i]): z for i, z in supports.base_levels(w).items()}
        self._ways = None
        streets = [r for r in w.roads if r.cls in STREETS and not r.tunnel and len(r.line) > 1] or \
                  [r for r in w.roads if r.drivable and len(r.line) > 1]
        self.lines = [LineString(r.line) for r in streets]
        self.widths = [r.width for r in streets]
        self.roads = shapely.STRtree(self.lines) if streets else None

    def height(self, p) -> float:
        return float(self.w.height(p[0], p[1]))

    def free(self, me: Building, poly, street_gap=0.3) -> bool:
        """True when nothing else stands on `poly` and it keeps clear of the carriageways."""
        if any(self.w.buildings[i] is not me for i in self.tree.query(poly, predicate="intersects")):
            return False
        if self.roads is None:
            return True
        near = self.roads.query(poly.buffer(9))
        return all(self.lines[i].distance(poly) > self.widths[i] / 2 + street_gap for i in near)

    def passages(self, poly):
        """Roads and paths below a raised building, where no pillar may stand. None if there are none."""
        if self._ways is None:
            lines = [LineString(r.line) for r in self.w.roads if not r.tunnel and len(r.line) > 1]
            self._ways = lines, [r.width / 2 for r in self.w.roads if not r.tunnel and len(r.line) > 1], shapely.STRtree(lines)
        lines, half, tree = self._ways
        hit = tree.query(poly, predicate="intersects")
        return shapely.union_all([lines[i].buffer(half[i] + 0.7) for i in hit]) if len(hit) else None

    def neighbour_top(self, me: Building, p) -> float:
        """Roof height (above ground) of another building at a point, 0 if there is none."""
        return max((self.w.buildings[i].height for i in self.tree.query(Point(p), predicate="within")
                    if self.w.buildings[i] is not me and self.w.buildings[i].min_height < 2.2), default=0.0)

    def edges(self, me: Building, ring: np.ndarray, z: float) -> list[Edge]:
        out = []
        nxt = np.roll(ring, -1, 0)
        side = nxt - ring
        size = np.maximum(np.hypot(*side.T), 1e-9)
        turn = [_cross(side[i - 1], side[i]) > 0.4 * size[i - 1] * size[i] for i in range(len(ring))]
        for i, (a, b) in enumerate(zip(ring, nxt)):
            e = b - a
            ln = float(np.hypot(*e))
            n = np.array((e[1], -e[0])) / max(ln, 1e-9)
            g = [self.height(a + e * t) - z for t in (0.0, 0.5, 1.0)]
            tops = [self.neighbour_top(me, a + e * t + n * 0.45) for t in ((0.5,) if ln < 1.5 else (0.15, 0.5, 0.85))]
            blank = sorted(tops)[len(tops) // 2]
            out.append(Edge(a, b, (min(g), max(g)), self._street((a + b) / 2, n), blank + g[1] if blank else -math.inf,
                            (turn[i], turn[(i + 1) % len(ring)])))
        return out

    def _street(self, m, n) -> float:
        if self.roads is None:
            return math.inf
        p = Point(m)
        best = math.inf
        for i in self.roads.query(p.buffer(45)):
            q = self.lines[i].interpolate(self.lines[i].project(p))
            d = np.array((q.x - m[0], q.y - m[1]))
            dist = float(np.hypot(*d))
            if dist > 0.5 and d @ n > 0.5 * dist:
                best = min(best, dist - self.widths[i] / 2)
        return best


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _rings(poly) -> list[np.ndarray]:
    poly = orient(poly, 1.0)
    return [np.asarray(r.coords)[:-1, :2].copy() for r in (poly.exterior, *poly.interiors)]


LOW = 3.9                                                    # walls below this leave a shop front no room to spare


def _levels(kind: str, height: float, floors: int) -> list[float]:
    """Storey floors from 0 to `height`, with a taller ground floor for shops and offices."""
    if kind in ("religious", "shed"):                        # high naves have a second row of windows
        return list(np.linspace(0.0, height, max(1, round(height / 13)) + 1)) if kind == "religious" else [0.0, height]
    if kind == "industrial":
        n = max(1, min(floors, int(height / 4.5)))
        return list(np.linspace(0, height, n + 1))
    n = min(max(floors, math.ceil(height / 4.4)), max(1, int(height / 2.55)))
    per = height / n
    first = min(4.0, max(per, height - (n - 1) * 2.7)) if kind in ("commercial", "office", "civic") and n > 1 else per
    return [0.0, *np.linspace(first, height, n)]


def _kind(b: Building) -> str:
    if b.kind == "industrial" and b.height > 18:
        return "office" if b.height > 60 else "commercial"
    if b.kind == "house" and b.floors > 5:
        return "apartments"
    if b.kind == "shed" and b.height > 6.5:
        return "house"
    return b.kind


def _front(edges: list[Edge], b: Building, kind: str) -> Edge:
    if b.front:                                              # settled before, by where the drive arrives
        at = Point(b.front)
        return min(edges, key=lambda e: LineString((e.a, e.b)).distance(at) - 0.01 * e.length)

    def score(e: Edge):
        if e.blank > 1 or e.length < 1.6:
            return -1e6 + e.length
        long = -abs(e.length - 9) if kind == "religious" else min(e.length, 12) * (0.4 if kind == "house" else 0.8)
        return (long - min(e.street, 60))
    return max(edges, key=score)


def _settle(b: Building, edges: list[Edge]) -> None:
    """Put the businesses of a building behind the closest wall that faces a street."""
    walls = [e for e in edges if (e.front or e.street < 16) and e.blank < 1 and e.length > 2.6]
    for x, y, use in b.shops if walls else ():
        if use in ("school", "court", "hospital", "station", "fire"):    # these are no shops, whatever the register says
            continue
        def away(e):
            t = float(np.clip((np.array((x, y)) - e.a) @ (e.b - e.a) / e.length ** 2, 0, 1))
            return float(np.hypot(*(e.a + (e.b - e.a) * t - (x, y)))), t
        e = min(walls, key=lambda e: away(e)[0])
        e.shops.append((away(e)[1] * e.length, use))


def _massing(poly, look: Look, height: float, levels: list[float], rnd: random.Random):
    """[(polygon, first storey, last storey)] with setbacks for tall buildings."""
    n = len(levels) - 1
    if height < 30 or poly.area < 380 or look.tower == "plain":
        return [(poly, 0, n)]
    if look.tower == "podium":
        cuts = [(rnd.choice((3, 4, 5)), rnd.uniform(2.5, 5.0))]
    else:
        cuts = [(int(n * 0.5), 2.4), (int(n * 0.72), 2.4), (int(n * 0.88), 2.2)]
    out, start, body = [], 0, poly
    for at, inset in cuts:
        small = body.buffer(-inset, join_style="mitre").simplify(0.2)
        if small.geom_type != "Polygon" or small.area < max(200, 0.45 * body.area) or at <= start:
            break
        out.append((body, start, at))
        body, start = small, at
    return [*out, (body, start, n)]


def all_plans(w: World, progress=lambda *_: None) -> tuple[Site, list[Plan]]:
    """All plans of a world, made once and shared by the ground and both versions of the buildings."""
    if getattr(w, "building_plans", None) is None:
        site, out = Site(w), []
        for i, b in enumerate(w.buildings):
            if i % 100 == 0:
                progress("Designing buildings", i / len(w.buildings))
            if (p := make(site, b)) is not None:
                out.append(p)
        w.building_plans = site, out
    return w.building_plans


def make(site: Site, b: Building) -> Plan | None:
    if b.special:
        return None
    poly = orient(b.poly.simplify(0.3), 1.0)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 5:
        return None
    w, kind = site.w, _kind(b)
    where = region(w.lat0, w.lon0, w)
    gen = seed(b)
    number = int(gen.integers(1 << 31))
    rnd = random.Random(number)
    rings = _rings(poly)
    edges = site.edges(b, rings[0], 0.0)
    party = [e for e in edges if e.blank > -math.inf and e.length > 3]
    hall = retail.hall(b, kind, edges, retail.face(site.lots, b, kind, edges))
    floors = 1 if hall else b.floors
    look = style(w, b, gen, terraced=bool(party)) if kind == b.kind else style(w, dataclasses.replace(b, kind=kind), gen, bool(party))
    front = _front(edges, b, kind)

    # roof: squared wings, a sheet over odd outlines, or flat
    span = poly.area / max(poly.minimum_rotated_rectangle.length / 4, 1)
    crown = None
    if b.roof_shape in ("dome", "onion", "pyramidal", "cone") and len(edges) >= 4 and not poly.interiors and poly.area > 0.75 * poly.convex_hull.area:
        half = math.sqrt(poly.area) / 2
        high = min(b.roof_height or half * {"onion": 1.8, "pyramidal": 0.8}.get(b.roof_shape, 1.0), b.height - b.min_height - 2.6)
        crown = (b.roof_shape, high) if high > 0.8 else None
    scan = b.scan if b.scan and not crown and not b.parent else None        # the roof as a laser saw it
    if scan and scan.shape:
        look.roof, look.pitch = scan.shape, scan.pitch or look.pitch
    steep = not crown and not (scan and scan.shape) and look.roof == "mansard" and kind not in ("shed", "religious", "industrial") and 4 <= b.floors <= 9 and b.height < 34
    attic = [offset_ok(r, [0.0 if e.blank > b.height - 4.5 else -ATTIC[0] for e in ee]) for r, ee in
             zip(rings, [edges, *(site.edges(b, r, 0.0) for r in rings[1:])])] if steep else [None]
    attic = None if any(r is None for r in attic) or Polygon(attic[0]).area < 40 or not Polygon(attic[0], attic[1:]).is_valid else attic
    pitched = look.roof != "flat" and not attic and not crown and not poly.interiors and b.floors <= 6 and \
        (span < (26 if where in ("alps", "nordic", "europe", "balkan") and poly.area < 1300 else 15) or kind in ("industrial", "religious")) and b.height < 24 or \
        bool(scan and scan.shape in ("gable", "hip", "shed") and not poly.interiors)
    # landmarks have their roofs mapped with their real height, often as a part of its own on top of the walls
    mapped = bool(b.parent) and b.roof_shape in MAPPED_ROOFS and 1.5 < b.roof_height <= b.height - b.min_height + 0.1 and not poly.interiors
    if mapped:
        attic, pitched, look.roof = None, True, MAPPED_ROOFS[b.roof_shape]
    wings, sheet = [], None
    rise = 0.0
    if pitched:
        ridge = None
        along = (front.b - front.a) / max(front.length, 0.1)
        if mapped:
            pass                                              # along the longer side
        elif len(party) >= 1 and kind != "religious":           # terraces: the ridge follows the street
            p = party[0]
            ridge = np.array(((p.b - p.a)[1], -(p.b - p.a)[0])) / p.length
        elif kind == "religious":
            ridge = np.array((along[1], -along[0]))
        if scan and scan.ridge and look.roof != "shed":
            ridge = np.array(scan.ridge)
        limit = b.roof_height if mapped else max(scan.top - scan.eave, 0.5) * 1.35 if scan and scan.shape else 9.0 if kind == "religious" else 7.0 if span > 15 else 5.5
        pitch = 20.0 if mapped else look.pitch                # as steep as it takes to reach the limit
        end = look.roof if look.roof in ("hip", "halfhip") else "hip" if look.roof == "mansard" else "gable"
        got = roofs.wings(rings[0], pitch, end, limit, ridge) if look.roof != "shed" and not b.cut else None
        if got:
            rings, wings = [got[0]], got[1]
            rise = wings[0].rise
        elif poly.area > 0.5 * poly.minimum_rotated_rectangle.area:
            sheet = roofs.sheet(rings[0], pitch if look.roof != "shed" else min(look.pitch, 0.28), limit, look.roof == "shed", ridge)
            rise = sheet.rise
        else:
            look.roof = "flat"
    else:
        look.roof = "flat"

    # floor level: at the street side, but never buried by the slope behind
    ground = [site.height(p) for r in rings for p in (*r, *(r + np.roll(r, -1, 0)) / 2)]
    lo, hi = min(ground), max(ground)
    raise_ = {"house": 0.45, "civic": 0.6, "religious": 0.45, "apartments": 0.3, "shed": 0.06}.get(kind, 0.12)
    if kind not in HOMELY and front.street < 3.5:
        raise_ = 0.12                                         # no room for steps on the pavement
    ends = site.height(front.a), site.height(front.b)
    z = max((max(ends) if kind in HOMELY else 0.7 * max(ends) + 0.3 * min(ends)) + raise_, hi + 0.1 - (0.9 if kind in HOMELY else 1.8))
    if kind == "shed" and poly.area < 40:                     # small enough to stand in the slope instead of on top of it
        z = min(z, (lo + hi) / 2 + 0.1)
    raised = b.min_height > supports.RAISED
    if b.parent:
        z = site.base[b.parent]
    if raised:
        z = site.base[b.parent] + b.min_height if b.parent else site.levels.get(id(b), lo + b.min_height)

    parapet = 0.0 if look.roof != "flat" else 0.35 if kind in ("house", "shed") else 0.9 if kind in ("commercial", "civic") else 0.7
    if attic:
        look.roof, look.tower, parapet = "mansard", "plain", 0.0
    if crown:
        look.tower, parapet = "plain", 0.0
    total = max(b.height - (b.min_height if raised else 0.0), 2.4)
    if rise:
        least = 2.3 if kind == "shed" else 2.7
        storeys = min(floors, max(1, round(total / 2.6))) if kind in ("house", "apartments", "commercial", "civic") else 1
        height = max(least * storeys, total - rise * (0.5 if kind != "religious" else 0.3), least)
    else:
        height = max(total - parapet - (ATTIC[1] if attic else crown[1] if crown else 0.0), 2.5)
    if mapped and rise:
        height = max(total - rise, 0.3)
    if scan and scan.shape:                                   # eaves where they were measured, whatever the floor level is
        height = max(scan.eave - max(z - (lo + hi) / 2, 0.0) - (parapet if not rise else 0.0), 2.3)
    if kind in ("commercial", "civic") and look.roof == "flat" and parapet and not raised:
        walls = height + parapet                              # a low roof hides behind a low edge, or no shop window fits below it
        parapet = min(parapet, max(0.3, walls - LOW))
        height = walls - parapet
        if height < LOW and look.cornice == "bracket":
            look.cornice = "plain"
    if b.shops and kind == "commercial" and not b.parent and not raised:
        height = max(height, 3.0 if rise else 3.3)            # door, sign and the edge of the roof
    levels = _levels("commercial" if b.shops and kind == "apartments" else kind, height, floors - bool(attic)) if height > 2 and not hall else [0.0, height]
    tiers = []
    body = Polygon(rings[0], rings[1:]) if not wings else None
    for part, i0, i1 in (_massing(body, look, height, levels, rnd) if body is not None else [(None, 0, len(levels) - 1)]):
        rr = rings if i0 == 0 else _rings(part)
        ee = [site.edges(b, r, z) for r in rr]
        retail.face(site.lots, b, kind, ee[0])
        if i0:
            for e in ee[0]:
                e.blank = -math.inf if e.blank < levels[i0] else e.blank
        if levels[-1] < 2:                                    # only the edge of a roof, without windows
            for e in (e for edges in ee for e in edges):
                e.blank = math.inf
        tiers.append(Tier(rr, ee, levels[i0:i1 + 1]))
    _front(tiers[0].edges[0], b, kind).front = True
    _settle(b, tiers[0].edges[0])
    for wg in wings:                                          # no overhang into a neighbour
        ends = [(wg.b0 + wg.a0) / 2, (wg.b1 + wg.a1) / 2]
        d = (ends[1] - ends[0]) / max(np.linalg.norm(ends[1] - ends[0]), 0.1)
        wg.party = (site.neighbour_top(b, ends[0] - d * 0.45) > 0, site.neighbour_top(b, ends[1] + d * 0.45) > 0)
    if party or kind == "shed":
        look.over = min(look.over, 0.2)
    plan = Plan(b, kind, look, where, number, z, lo - z, tiers, wings, sheet, parapet, raised, crown, attic, hall=hall)
    if raised:
        long = max(edges, key=lambda e: e.length)
        plan.posts, plan.cores = supports.design(site, b, poly, (long.b - long.a) / max(long.length, 0.1))
    return plan


