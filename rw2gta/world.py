"""Location data model: projects Overture vectors and elevation into local metres.

`w.height(x, y)` is the graded terrain (road profiles, building pads, sea and lake beds).
`w.surface(x, y)` is what a person stands on once `ground.build` has run: the same terrain
with carriageways and car parks a kerb lower. Bridge decks are above both: use `Road.z`.

Local frame: x east, y north, metres, origin at the bbox centre. Heights are metres
above the map's water level after `World.z_shift` is applied, so sea level is z = 0
(the height of GTA V's ocean).
"""
from __future__ import annotations

import copy
import dataclasses
import io
import math
import re
import zlib
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely import wkb
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from . import access, lanes, osm, overture, santos

M_LAT = 111_320.0
# carriageway width in metres by Overture road class
ROAD_WIDTH = {
    "motorway": 15.0, "trunk": 13.0, "primary": 12.0, "secondary": 11.0, "tertiary": 9.5,
    "residential": 8.0, "unclassified": 7.5, "living_street": 6.0, "service": 4.5,
    "pedestrian": 5.0, "track": 3.0, "footway": 1.8, "path": 1.5, "cycleway": 2.2, "steps": 1.8,
    "bridleway": 1.8, "unknown": 5.0,
}
WATER_WIDTH = {"river": 24.0, "canal": 12.0, "stream": 3.0}  # of rivers mapped as a line only
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential",
            "unclassified", "living_street", "service"}
TRADE = {"retail", "supermarket", "kiosk", "shop", "mall"}     # classes of buildings with customers
PUDDLE = 90.0               # m2; smaller waters only look like a hole in the ground
STREETS = DRIVABLE - {"service", "motorway"}
LAYOUT = ("lanes", "turn", "width", "parking", "cycleway", "sidewalk", "lane_markings", "junction")     # tags that change how a street looks


@dataclasses.dataclass
class Road:
    id: str
    line: np.ndarray            # (N, 2) local metres
    cls: str
    width: float
    lanes: int
    oneway: bool
    name: str = ""
    subclass: str = ""
    bridge: bool = False
    tunnel: bool = False
    level: int = 0
    connectors: list[tuple[str, float]] = dataclasses.field(default_factory=list)
    surface: str = ""            # paved, paving_stones, gravel, dirt, unpaved or empty
    tags: dict = dataclasses.field(default_factory=dict)    # of the OpenStreetMap way, see osm.WANTED
    speed: tuple | None = None   # (limit, "mph" or "km/h")
    layout: lanes.Layout | None = None                      # set by lanes.assign for all streets
    z: np.ndarray | None = None  # (N,) kerb-top height along `line`, set by terrain.grade; the only height of a bridge

    @property
    def drivable(self) -> bool:
        return self.cls in DRIVABLE


@dataclasses.dataclass
class Building:
    id: str
    poly: Polygon
    height: float
    floors: int
    kind: str                   # house|apartments|commercial|office|industrial|civic|religious|shed
    height_known: bool
    roof_shape: str = ""
    facade_color: str = ""
    facade_material: str = ""
    roof_color: str = ""
    min_height: float = 0.0
    name: str = ""
    roof_height: float = 0.0
    parent: str = ""            # id of the building this is a part of
    family: str = ""            # shared by buildings that were built as one and so look alike
    front: tuple = ()           # point on the front wall, if something already decided which one it is
    garage: bool = False        # a garage of its own, with a drive to its door
    cls: str = ""               # class in the map data, more precise than `kind`
    known: bool = False         # the kind comes from the map and is no guess
    use: str = ""               # what is in it, see places.USES
    shops: list = dataclasses.field(default_factory=list)    # (x, y, use) of the businesses in it
    model: str = ""             # shared by houses of one design in different colours, see `streets`
    era: str = ""               # old | postwar | ranch | estate
    seen_from_above: bool = False    # the roof colour comes from an aerial photo
    dwelling: bool = False      # small, but surely no garage
    wall_seen: tuple = ()       # wall colour in a street photo
    scan: object = None         # lidar.Scan: the roof as a laser saw it
    special: str = ""           # not a building with walls and windows, see `special`
    trade: bool = False         # stands on land for shops, or is one according to the map
    counted: bool = False       # somebody counted its storeys
    stand: object = None        # stadiums.Stand: bleachers beside a field
    cut: bool = False           # lost a corner that stood in the way of turning cars, see `turns`


@dataclasses.dataclass
class Area:
    poly: Polygon
    cls: str
    sport: str = ""             # of a pitch
    surface: str = ""           # what the map says about it, for pitches and tracks


@dataclasses.dataclass
class Feature:
    x: float
    y: float
    cls: str
    tags: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Options:
    """Quality settings: how much detail the game has to draw."""
    name: str = "balanced"
    detail: float = 300.0       # metres up to which buildings show their full detail
    plants: int = 9000
    cars: int = 300             # parking places that can hold a car
    rooms: int = 160            # places one can walk into at most, 0 for none
    share: float = 1.0          # square kilometres these numbers have to do for; blocks of a large map get their part
    season: str = "auto"        # or "winter": snow where winters have it
    alone: bool = False         # lies where Los Santos is and hides it, see santos.py; always so above blocks.BESIDE


QUALITY = {o.name: o for o in (Options("performance", 180.0, 4000, 150, 60), Options(), Options("high", 450.0, 14000, 600, 320))}


class World:
    options = QUALITY["balanced"]

    def __init__(self, bbox, half_w, half_h):
        self.bbox, self.half_w, self.half_h = bbox, half_w, half_h
        self.lon0, self.lat0 = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        self.kx = M_LAT * math.cos(math.radians(self.lat0))
        self.roads: list[Road] = []
        self.buildings: list[Building] = []
        self.boats: list[Building] = []         # moored barges, taken out of `buildings` by terrain.grade
        self.areas: list[Area] = []
        self.barriers: list[tuple] = []         # mapped (line, fence|hedge|wall|..., tags)
        self.guides = None                      # direction signs of highways, see guide.py
        self.rails: list = []                   # tracks above the ground, see rail.py
        self.platforms: list = []               # (outline, beside a railroad and not a tram)
        self.stations: list = []                # (x, y, name)
        self.lawns: list = []                   # green ground in business areas, see lots.py
        self.bare: list = []                    # strips beside streets that have no pavement, see pavements.py
        self.canopy = self.landcover = None     # raster.Picture of tree heights and of land cover, see nature.fill
        self.climate = None                     # climate.Climate, see climate.of
        self.features: list[Feature] = []
        self.water = Polygon()                  # all open water
        self.pools: list[Polygon] = []          # swimming pools, part of `water` as well
        self.lakes: list[tuple[Polygon, float | None]] = []  # inland part of it: (polygon, level or None if it slopes)
        self.layers: dict[str, Polygon] = {}    # ground cover by name, set by ground.build
        self.strata = None                      # ground.Strata, set by ground.build
        self.place = ""
        self.z_shift = 0.0
        self.credits: list[str] = []           # sources that want to be named, besides the map data
        self.dem = np.zeros((2, 2))
        self.dem_step = 1.0
        self.land = self.bed = self.water_z = None  # grids like dem: dry ground, water bed, water surface (terrain.grade)
        self.copernicus = False                 # whether that survey was used, for the credits
        self.city = None                        # (height, weight) grids: level ground of dense blocks, see _level_city
        self.x0, self.y0, self.x1, self.y1 = -half_w, -half_h, half_w, half_h
        self.extent = box(-half_w, -half_h, half_w, half_h)
        self.core = self.extent                 # the part of `extent` that is built, see `view`
        self.alone = self.options.alone or 2 * max(half_w, half_h) > santos.BESIDE
        self.origin = santos.MIDDLE if self.alone else santos.SEA     # where the middle of the map lies in the game

    @classmethod
    def around(cls, lat: float, lon: float, width: float, height: float | None = None) -> "World":
        height = height or width
        kx = M_LAT * math.cos(math.radians(lat))
        dx, dy = width / 2 / kx, height / 2 / M_LAT
        return cls((lon - dx, lat - dy, lon + dx, lat + dy), width / 2, height / 2)

    def project(self, geom):
        return shapely.transform(
            geom, lambda c: np.column_stack(((c[:, 0] - self.lon0) * self.kx, (c[:, 1] - self.lat0) * M_LAT)))

    def height(self, x, y):
        """Bilinear terrain height (metres, water level = 0) at local coordinates."""
        return self.sample(self.dem, x, y)

    def surface(self, x, y):
        """Final walkable ground height including the kerb drop of carriageways (vectorised, ignores bridge decks)."""
        return self.strata.z(x, y) if self.strata else self.height(x, y)

    def sample(self, grid, x, y):
        n = grid.shape
        fx = np.clip((np.asarray(x, float) - self.x0) / self.dem_step, 0, n[1] - 1.001)
        fy = np.clip((np.asarray(y, float) - self.y0) / self.dem_step, 0, n[0] - 1.001)
        i, j = fy.astype(int), fx.astype(int)
        v, u = fy - i, fx - j
        return ((grid[i, j] * (1 - u) + grid[i, j + 1] * u) * (1 - v)
                + (grid[i + 1, j] * (1 - u) + grid[i + 1, j + 1] * u) * v)

    def grid_points(self):
        """Coordinates (X, Y) of the elevation grid nodes."""
        ny, nx = self.dem.shape
        return np.meshgrid(np.arange(nx) * self.dem_step + self.x0, np.arange(ny) * self.dem_step + self.y0)

    def mine(self, x, y):
        """Which points belong to `core`. Neighbouring views share no point and miss none."""
        x, y, (x0, y0, x1, y1) = np.asarray(x, float), np.asarray(y, float), self.core.bounds
        return (x >= x0) & (y >= y0) & ((x < x1) | (x1 >= self.x1)) & ((y < y1) | (y1 >= self.y1))

    def view(self, core: Polygon, margin: float) -> "World":
        """The part of a loaded map around `core`, in the same coordinates. Only `core` gets built; the margin is there
        so that streets, yards and walls at its border come out as they do in the view next to it."""
        v, step = copy.copy(self), self.dem_step
        for name in [n for n in vars(v) if n.startswith("_") or n in ("half_w", "half_h", "bbox")]:
            delattr(v, name)                                 # caches of the whole map, and sizes that no longer hold
        x0, y0, x1, y1 = core.bounds
        i0, j0 = (max(0, math.floor((a - margin - b) / step)) for a, b in ((x0, self.x0), (y0, self.y0)))
        i1, j1 = (math.ceil((a + margin - b) / step) for a, b in ((x1, self.x0), (y1, self.y0)))
        v.x0, v.y0 = self.x0 + i0 * step, self.y0 + j0 * step
        v.x1, v.y1 = min(self.x0 + i1 * step, self.x1), min(self.y0 + j1 * step, self.y1)
        v.extent, v.core, v.options, v.layers, v.strata = box(v.x0, v.y0, v.x1, v.y1), core, self.options, {}, None
        cut = lambda g: None if g is None else g[j0:j1 + 2, i0:i1 + 2].copy()
        v.dem, v.land, v.bed, v.water_z = map(cut, (self.dem, self.land, self.bed, self.water_z))
        v.city = tuple(map(cut, self.city)) if self.city else self.city

        def near(items, shape, reach=0.0):
            hit = shapely.dwithin(np.array([shape(i) for i in items], object), v.extent, reach) if len(items) else ()
            return [i for i, h in zip(items, hit) if h]
        inside = lambda items: [i for i in items if v.x0 <= i.x <= v.x1 and v.y0 <= i.y <= v.y1]
        v.roads = near([r for r in self.roads if len(r.line) > 1], lambda r: shapely.LineString(r.line), 30.0)
        v.buildings = near(self.buildings, lambda b: b.poly)
        whole = {b.parent for b in v.buildings if b.parent}
        if whole:                                            # all parts of a building stand on the same floor
            v.buildings = [b for b, n in zip(self.buildings, shapely.intersects(np.array([b.poly for b in self.buildings], object), v.extent)) if n or b.parent in whole]
        v.boats, v.areas = near(self.boats, lambda b: b.poly), near(self.areas, lambda a: a.poly)
        v.barriers, v.features, v.places = near(self.barriers, lambda b: b[0]), inside(self.features), inside(getattr(self, "places", ()))
        v.pools = near(self.pools, lambda p: p)
        v.water = shapely.make_valid(self.water.intersection(v.extent))
        v.water = shapely.union_all(_polys(v.water)) if not v.water.is_empty else Polygon()
        v.lakes = [(q, level) for p, level in self.lakes if p.intersects(v.extent) for q in _polys(p.intersection(v.extent))]
        v.guides = None if self.guides is None else inside(self.guides)
        v.venues = near(getattr(self, "venues", ()), lambda q: q.outline.buffer(50))
        v.bare = near(self.bare, lambda p: p)
        v.rails = near([r for r in getattr(self, "rails", ()) if len(r.line) > 1], lambda r: shapely.LineString(r.line), 30.0)
        v.platforms = near(getattr(self, "platforms", ()), lambda p: p[0])
        v.lawns = near(self.lawns, lambda p: p)
        v.turns = near(getattr(self, "turns", None) or [], lambda p: p)
        v.obstacles = near(getattr(self, "obstacles", ()), lambda p: p)
        for name in ("canopy", "landcover"):
            if getattr(self, name) is not None:
                setattr(v, name, getattr(self, name).crop(v.x0, v.y0, v.x1, v.y1))
        return v


# ---------------------------------------------------------------- elevation

COARSE = ("srtm", "eudem", "gmted", "etopo")   # 30 m or worse, and measured from above: roofs are part of the "ground"


def is_coarse(sources) -> bool:
    """Whether no better survey covers a place. A tile names the coarse ones too when they only fill gaps, as in Manhattan."""
    return bool(sources) and all(s.startswith(COARSE) for s in sources)


def _tile(z, x, y, cache: Path, sources: set) -> np.ndarray:
    """Heights of one tile; `sources` collects the surveys they come from."""
    f = cache / "terrarium" / f"{z}_{x}_{y}.png"
    note = f.with_suffix(".txt")
    if not f.exists() or not note.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        about = {}
        f.write_bytes(overture._get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png", about=about))
        note.write_text(about.get("x-amz-meta-x-imagery-sources", ""), encoding="utf-8")
    sources.update(s.strip().split("/")[0] for s in note.read_text(encoding="utf-8").split(","))
    a = np.asarray(Image.open(io.BytesIO(f.read_bytes())).convert("RGB")).astype(np.float64)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
        a = np.apply_along_axis(lambda m: np.convolve(m, k, "valid"), ax, p)
    return a


def load_dem(w: World, cache: Path, step: float = 5.0, zoom: int = 14) -> None:
    n = 2 ** zoom * 256
    xs = np.arange(-w.half_w, w.half_w + step, step)
    ys = np.arange(-w.half_h, w.half_h + step, step)
    lon, lat = w.lon0 + xs / w.kx, np.radians(w.lat0 + ys / M_LAT)
    px = (lon + 180) / 360 * n - 0.5
    py = (1 - np.arcsinh(np.tan(lat)) / math.pi) / 2 * n - 0.5
    x0, x1 = int(px.min() // 256), int((px.max() + 1) // 256)
    y0, y1 = int(py.min() // 256), int((py.max() + 1) // 256)
    sources: set[str] = set()
    img = np.vstack([np.hstack([_tile(zoom, x, y, cache, sources) for x in range(x0, x1 + 1)]) for y in range(y0, y1 + 1)])
    hole = img < -450                                        # gaps in the water of some surveys, with false depths at their rims
    if hole.any() and not hole.all():
        hole = _spread(hole, 4)
        img = np.where(hole, np.percentile(img[~hole], 1), img)
    fx, fy = px - x0 * 256, py - y0 * 256
    j, i = np.floor(fx).astype(int), np.floor(fy).astype(int)
    j, i = np.clip(j, 0, img.shape[1] - 2), np.clip(i, 0, img.shape[0] - 2)
    u, v = (fx - j)[None, :], (fy - i)[:, None]
    g = lambda a, b: img[np.ix_(a, b)]
    h = (g(i, j) * (1 - u) + g(i, j + 1) * u) * (1 - v) + (g(i + 1, j) * (1 - u) + g(i + 1, j + 1) * u) * v
    w.dem, w.dem_step = h, step
    coarse = is_coarse(sources)
    if coarse:
        h = _without_towers(w, _bare_ground(w, h, cache), cache)
    # surveys contain bumps of houses and trees and streets need a smooth base, but mountains keep their edges
    x, y = w.grid_points()
    near = [shapely.LineString(r.line) for r in w.roads if r.drivable and len(r.line) > 1] + [b.poly for b in w.buildings]
    away = np.full(x.size, 200.0)
    if near:
        hit, d = shapely.STRtree(near).query_nearest(shapely.points(x.ravel(), y.ravel()), max_distance=200.0, return_distance=True, all_matches=False)
        away[hit[0]] = d
    wild = np.clip((away.reshape(x.shape) - 20) / 70, 0, 1)
    wild = _blur(wild * wild * (3 - 2 * wild), 2.0)
    w.dem = _blur(h, 12.0 / step) * (1 - wild) + _blur(h, (7.0 if coarse else 4.0) / step) * wild
    if coarse:
        _level_city(w, h)
    w.dem = w.dem + _crags(w, x, y) * wild


def _bare_ground(w: World, h: np.ndarray, cache: Path) -> np.ndarray:
    """The newer 30 m survey where the older ones are coarse, minus the trees and houses it saw from above."""
    from . import raster
    try:
        seen = raster.dem30(w, cache)
    except (OSError, ValueError) as error:
        print("no 30 m elevation:", error)
        return h
    if seen is None:
        return h
    x, y = w.grid_points()
    new = seen.smooth(x, y)
    if np.ptp(new) == 0 and np.ptp(h) > 3:                   # a gap in the survey
        return h
    w.copernicus = True
    cover = np.zeros(x.shape)
    if w.canopy is not None:
        cover = w.canopy.value(x, y) * 0.75
    if w.buildings:                                          # towers are left to _without_towers
        p, b = shapely.STRtree([b.poly for b in w.buildings]).query(shapely.points(x.ravel(), y.ravel()), predicate="within")
        roof = np.zeros(x.size)
        roof[p] = [min(w.buildings[k].height, 9.0) * 0.6 for k in b]
        cover = np.maximum(cover, roof.reshape(x.shape))
    return new - _blur(cover, 13.0 / w.dem_step)


def _spread(a: np.ndarray, n: int = 1) -> np.ndarray:
    """The highest value among the neighbours."""
    for _ in range(n):
        p = np.pad(a, 1, mode="edge")
        a = np.max([p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)], axis=0)
    return a


def _bend(weight: np.ndarray, wanted: np.ndarray, stiff: float, start: np.ndarray, turns: int = 60) -> np.ndarray:
    """A sheet pulled towards `wanted` with `weight` that resists bending: conjugate gradients on its cosine waves."""
    def waves(n):
        k = np.arange(n)
        c = np.cos(np.pi * (k[:, None] + 0.5) * k[None] / n)
        return c / np.linalg.norm(c, axis=0), 2 - 2 * np.cos(np.pi * k / n)
    (cy, ey), (cx, ex) = waves(weight.shape[0]), waves(weight.shape[1])
    bend = stiff * (ey[:, None] + ex[None]) ** 2
    up, down = (lambda a: cy @ a @ cx.T), (lambda a: cy.T @ a @ cx)
    ease = 1 / (bend + weight.mean() / 2)
    x = down(start)
    r = down(weight * wanted) - bend * x - down(weight * up(x))
    p = q = ease * r
    size = (r * q).sum()
    for _ in range(turns):
        if size < 1e-9:
            break
        ap = bend * p + down(weight * up(p))
        step = size / (p * ap).sum()
        x, r = x + step * p, r - step * ap
        q = ease * r
        size, old = (r * q).sum(), size
        p = q + size / old * p
    return up(x)


def _without_towers(w: World, h: np.ndarray, cache: Path | None = None, cell: float = 30.0, margin: float = 1200.0) -> np.ndarray:
    """Coarse surveys turn downtowns into hills, up to 60 m high. The ground is a stiff sheet over the map and its surroundings. It holds on to
    open land and to rises that the buildings there cannot explain, so real hills stay; between towers it only follows the lowest places."""
    if not w.buildings or max(b.height for b in w.buildings) < 9:
        return h
    from . import raster
    BUILT, TREES, WATER = 50, 10, 80
    around = cover = None
    if cache is not None:
        big = World.around(w.lat0, w.lon0, 2 * max(w.half_w, w.half_h) + 2 * margin)
        try:
            around, cover = raster.dem30(big, cache), raster.cover(big, cache)
        except (OSError, ValueError) as error:
            print("no elevation around the map:", error)
    if around is None or cover is None:                      # then the map alone has to do
        around, margin = None, 0.0
    xs, ys = (np.linspace(-half - margin, half + margin, int(2 * (half + margin) // cell) + 1) for half in (w.half_w, w.half_h))
    x, y = np.meshgrid(xs, ys)
    inside = (np.abs(x) <= w.half_w) & (np.abs(y) <= w.half_h)
    column, row = (x + w.half_w) / w.dem_step, (y + w.half_h) / w.dem_step

    def at(grid, i, j):                                      # bilinear, `i` down and `j` across in cells of the grid
        i, j = np.clip(i, 0, grid.shape[0] - 1.001), np.clip(j, 0, grid.shape[1] - 1.001)
        a, b = i.astype(int), j.astype(int)
        u, v = i - a, j - b
        return (grid[a, b] * (1 - v) + grid[a, b + 1] * v) * (1 - u) + (grid[a + 1, b] * (1 - v) + grid[a + 1, b + 1] * v) * u

    seen = at(_blur(h, 0.3 * cell / w.dem_step), row, column)
    kind = np.full(x.shape, BUILT)
    if around is not None:
        other = around.smooth(x, y)
        other += np.median((seen - other)[inside])           # the two may use another zero
        seen, kind = np.where(inside, seen, other), cover.value(x, y)
    o = np.array([-10.0, 0.0, 10.0]) * cell / 30
    px, py = x[..., None, None] + o[:, None], y[..., None, None] + o
    p, b = shapely.STRtree([b.poly for b in w.buildings]).query(shapely.points(px.ravel(), py.ravel()), predicate="within")
    tall = np.zeros(px.size)
    np.maximum.at(tall, p, np.array([b.height for b in w.buildings])[b])
    tall = tall.reshape(px.shape)
    roofs = _blur(tall.mean((2, 3)), 1.0) / np.maximum(_blur(inside.astype(float), 1.0), 0.2)
    peak = tall.max((2, 3))
    reach = _spread(peak, 2)
    for _ in range(10):                                      # the survey smears a tower over its neighbourhood
        peak = np.maximum(peak, _spread(peak) - 1.5 * cell)
    built = roofs + np.clip(_blur(np.maximum(peak, reach), 1.0) - 25, 0, None)       # metres that buildings can explain
    honest = 1 / (1 + (built / 8) ** 2)

    shut = np.isin(kind, (BUILT, TREES)).astype(float)
    free = _blur(shut, 1.6) < 0.12
    free_part = np.clip(1 - 2 * _blur((kind == BUILT).astype(float), 0.8), 0, 1) * (kind != TREES)
    trust = np.where(inside, np.maximum(1 / (1 + (roofs / 3) ** 2), honest), np.where(free, np.maximum(free_part, 0.1), np.where(kind == TREES, 0.03, 0.1)))
    trust = np.where(kind == WATER, 0.3, trust)
    above = np.where(inside, honest, free)                   # how much a place above the sheet still pulls it up
    wanted = seen - np.where(inside, 0.2 * roofs * honest, 0)
    ground = _blur(wanted, 6.0)
    for _ in range(14):
        rest = wanted - ground
        faint = 0.02 / np.sqrt(1 + (np.clip(rest, 0, None) / 3) ** 2)
        weight = trust * np.where(rest > 0, np.maximum(faint, above), 1.0)
        ground = _bend(weight, wanted, 20.0, ground)
    change = np.minimum((seen - ground) * np.clip((built - 1.5) / 4, 0, 1), built * (1 + (built / 10) ** 4))      # low houses explain little
    fx, fy = w.grid_points()
    return h - at(change, (fy - ys[0]) / (ys[1] - ys[0]), (fx - xs[0]) / (xs[1] - xs[0]))


def _crags(w: World, x, y) -> np.ndarray:
    """Ledges and gullies finer than any worldwide survey: nothing on flat land, up to about two metres on steep slopes."""
    slope = np.hypot(*np.gradient(_blur(w.dem, 3.0), w.dem_step))
    strong = np.clip((slope - 0.35) / 0.6, 0, 1)
    if not strong.any():
        return np.zeros(x.shape)
    rng = np.random.default_rng(zlib.crc32(f"{w.lat0:.4f},{w.lon0:.4f} crags".encode()))
    out = np.zeros(x.shape)
    for wide, high in ((70.0, 1.6), (34.0, 0.8)):
        n = rng.standard_normal(x.shape)
        n = _blur(n, wide / 6 / w.dem_step)
        out += (1 - 2 * np.abs(n / n.std()).clip(0, 1.6) / 1.6) * high      # ridges rather than waves
    return out * strong


def _level_city(w: World, h: np.ndarray, sigma: float = 38.0) -> None:
    """Coarse surveys see the roofs of a city as bumps in the ground and its quays as gentle slopes. Sets `w.city`, the
    ground averaged over dense blocks and continued at street level to the waterline, for terrain.grade."""
    x, y = w.grid_points()
    inside = lambda polys: np.isin(np.arange(x.size), shapely.STRtree(polys).query(
        shapely.points(x.ravel(), y.ravel()), predicate="within")[0]).reshape(x.shape) if polys else np.zeros(x.shape, bool)
    r = sigma / w.dem_step
    built = _blur(inside([b.poly for b in w.buildings]).astype(float), r)
    dry = 1.0 - inside(_polys(w.water.buffer(12.0)))
    share = _blur(dry, r)
    smooth = np.where(share > 0.02, _blur(h * dry, r) / np.maximum(share, 0.02), w.dem)
    w.city = smooth, np.clip((built / np.maximum(share, 0.25) - 0.05) / 0.08, 0, 1)


# ---------------------------------------------------------------- vectors

_KINDS = {
    "house": "house", "detached": "house", "semidetached_house": "house", "terrace": "house", "bungalow": "house",
    "residential": "house", "apartments": "apartments", "dormitory": "apartments", "hotel": "apartments",
    "retail": "commercial", "commercial": "commercial", "supermarket": "commercial", "kiosk": "commercial",
    "office": "office", "industrial": "industrial", "warehouse": "industrial", "manufacture": "industrial",
    "factory": "industrial", "hangar": "industrial", "church": "religious", "cathedral": "religious",
    "mosque": "religious", "temple": "religious", "chapel": "religious", "synagogue": "religious",
    "train_station": "civic", "garage": "shed", "garages": "shed", "shed": "shed", "carport": "shed", "roof": "shed", "outbuilding": "shed",
}
_SUB = {"residential": "house", "commercial": "commercial", "industrial": "industrial", "religious": "religious",
        "education": "civic", "civic": "civic", "medical": "civic", "outbuilding": "shed", "transportation": "industrial",
        "entertainment": "commercial", "service": "shed", "military": "industrial", "agricultural": "industrial"}
DEFAULT_FLOORS = {"house": 2, "apartments": 4, "commercial": 2, "office": 5, "industrial": 2, "civic": 3,
                  "religious": 3, "shed": 1}


def _polys(g):
    g = shapely.make_valid(g)
    return [q for p in shapely.get_parts(g) for q in shapely.get_parts(p) if isinstance(q, Polygon) and not q.is_empty]


def _rule(rows, *path):
    """First value of an Overture linear-referenced rule list, or None."""
    for r in rows or []:
        for p in path:
            r = (r or {}).get(p) if isinstance(r, dict) else None
        if r is not None:
            return r
    return None


def _between(rule, at) -> bool:
    a, b = rule["between"] or (0.0, 1.0)
    return a <= at <= b


def _split_by_rules(road: Road, flags, levels, ways=()) -> list[Road]:
    """Cut a segment where its bridge and tunnel flags start and end, and where `ways` [(start, end, tags)] differ."""
    flags = [f for f in flags or [] if {"is_bridge", "is_tunnel"} & set(f["values"])]
    length = float(np.hypot(*np.diff(road.line, axis=0).T).sum())
    cuts = [0.0]
    ways = sorted(ways, key=lambda v: v[0])
    layout = lambda tags: {k: v for k, v in tags.items() if k.startswith(LAYOUT)}
    borders = [b[0] for a, b in zip(ways, ways[1:]) if layout(a[2]) != layout(b[2])]
    for c in sorted([float(v) for f in flags for v in f["between"] or ()] + borders):
        if (c - cuts[-1]) * length > 1 and (1 - c) * length > 1:
            cuts.append(c)
    cuts = [0.0, *_at_joints(road, cuts[1:])]
    parts = split_road(road, cuts[1:])
    for p, a, b in zip(parts, cuts, cuts[1:] + [1.0]):
        values = {v for f in flags if _between(f, (a + b) / 2) for v in f["values"]}
        p.bridge, p.tunnel = "is_bridge" in values, "is_tunnel" in values
        p.tags = road.tags | next((t for x, y, t in ways if x <= (a + b) / 2 <= y), {})
        p.level = next((int(v["value"]) for v in levels or [] if v["value"] and _between(v, (a + b) / 2)), 0)
    return parts


def _at_joints(road: Road, fractions) -> list[float]:
    """Cuts moved onto a junction that is less than 1.5 m away: one beside it would tear an arm off the junction."""
    length = float(np.hypot(*np.diff(road.line, axis=0).T).sum())
    inner = [f for _, f in road.connectors if 0 < f < 1]
    return sorted({min((f for f in inner if abs(f - c) * length < 1.5), key=lambda f: abs(f - c), default=float(c)) for c in fractions})


def split_road(road: Road, fractions) -> list[Road]:
    """Cut a road at fractions of its length. The parts share the connector that is there, or a synthetic one."""
    if not len(fractions):
        return [road]
    steps = np.hypot(*np.diff(road.line, axis=0).T)
    fractions = _at_joints(road, fractions)
    real = {f for _, f in road.connectors}
    at = np.concatenate(([0], np.cumsum(steps))) / steps.sum()
    ends = [0.0, *fractions, 1.0]
    point = lambda f: np.array([np.interp(f, at, road.line[:, 0]), np.interp(f, at, road.line[:, 1])])
    out = []
    for i, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        inner = road.line[(at > a + 1e-9) & (at < b - 1e-9)]
        joints = [(f"{road.id}#{i}", 0.0)] if i and a not in real else []
        joints += [(c, float(np.clip((f - a) / (b - a), 0, 1))) for c, f in road.connectors if a <= f <= b]
        joints += [(f"{road.id}#{i + 1}", 1.0)] if b < 1 and b not in real else []
        out.append(dataclasses.replace(road, id=f"{road.id}#{i}" if i else road.id,
                                       line=np.vstack((point(a), inner, point(b))), connectors=joints))
    return out


CAMPUS = ("school", "college", "university")


def _kind(b: dict, area: float, landuse: str) -> str:
    k = _KINDS.get(b["class"] or "") or _SUB.get(b["subtype"] or "")
    if k == "house" and area > 450:
        k = "apartments"
    if k:
        return k
    if area < 35:
        return "shed"
    if landuse in ("industrial",):
        return "industrial"
    if landuse in ("commercial", "retail"):
        return "commercial"
    if landuse in CAMPUS:                                    # sheds for equipment, kiosks and class rooms, nobody's home
        return "civic"
    if landuse == "residential" and area < 800:              # villas
        return "house"
    return "house" if area < 260 else ("commercial" if area < 1500 else "industrial")


def _in_parts(b: Building, parts) -> list[Building]:
    """Landmarks are mapped in parts, each with its own height and roof. Ground that no part covers keeps the usual height of the parts."""
    out = []
    for r, polys in parts:
        height = float(r["height"] or (r["num_floors"] or 0) * 3.3 or b.height)
        low = float(r["min_height"] or (r["min_floor"] or 0) * 3.3)
        if height - low < 1:
            continue
        for i, p in enumerate(polys):
            out.append(dataclasses.replace(
                b, id=f"{r['id']}#{i}", poly=p, height=min(height, 600.0), floors=int(r["num_floors"] or max(1, round((height - low) / 3.3))), height_known=True,
                roof_shape=r["roof_shape"] or "", facade_color=r["facade_color"] or b.facade_color, facade_material=r["facade_material"] or b.facade_material,
                roof_color=r["roof_color"] or b.roof_color, min_height=low, roof_height=float(r["roof_height"] or 0), parent=b.id))
    if not out:
        return [b]
    standing = [q for q in out if q.min_height < 2]
    rest = b.poly.difference(unary_union([q.poly for q in standing]).buffer(0.05)).buffer(-0.4, join_style="mitre").buffer(0.4, join_style="mitre")
    tops = np.sort([q.height for q in standing] or [b.height])
    height = min(b.height, float(tops[len(tops) // 2]))
    for i, p in enumerate(_polys(rest)):
        if p.area > 12:
            out.append(dataclasses.replace(b, id=f"{b.id}#{i}", poly=p, height=height, floors=max(1, round(height / 3.3)), roof_shape="", roof_height=0.0, parent=b.id))
    return out


def add_signs(w: World, found) -> None:
    """Features for signs mapped one by one. Stop and give-way signs join those of Overture unless they are there already."""
    have = [(f.cls, f.x, f.y) for f in w.features if f.cls in ("stop", "give_way")]
    for lon, lat, tags in found:
        kind, p = osm.sign_kind(tags), w.project(Point(lon, lat))
        if kind is None or not w.extent.contains(p):
            continue
        if kind in ("stop", "give_way"):
            if not any(c == kind and math.hypot(x - p.x, y - p.y) < 15 for c, x, y in have):
                w.features.append(Feature(p.x, p.y, kind, tags))
        else:
            w.features.append(Feature(p.x, p.y, "sign", {**tags, "shows": kind}))


def load_vectors(w: World, cache: Path, release: str | None = None, progress=lambda *_: None) -> None:
    from . import aerial, lidar, measured, panorama, places, rail, special, stadiums, streets as ages      # need the classes above
    release = release or overture.pick_release(cache)
    ext = w.extent
    raw = {}
    for i, k in enumerate(("segment", "building", "building_part", "water", "land_use", "land", "infrastructure", "place")):
        progress(f"Downloading {k.replace('_', ' ')} data", i / 8)
        raw[k] = overture.fetch(k, w.bbox, cache, release)
    geom = lambda r: w.project(wkb.loads(bytes(r["geometry"])))

    built = shapely.STRtree([geom(r) for r in raw["building"] if not r["is_underground"]])
    waters = []
    for r in raw["water"]:
        g, cls = geom(r), r["class"] or ""
        if r["subtype"] in ("physical", "spring") or cls == "swimming_pool":
            if cls == "swimming_pool" and g.geom_type.endswith("Polygon") and ext.contains(g) and not len(built.query(g, predicate="intersects")):
                w.pools += [p for p in _polys(g) if p.area > 8]
            continue
        if g.geom_type.endswith("LineString"):
            if cls not in WATER_WIDTH or len(built.query(g, predicate="intersects")):
                continue                                     # a stream mapped through houses runs in a pipe
            g = g.buffer(WATER_WIDTH[cls] / 2)
        if not g.geom_type.endswith("Polygon"):
            continue
        parts = _polys(shapely.make_valid(g).intersection(ext))
        if r.get("is_intermittent"):
            w.areas += [Area(p, "riverbed") for p in parts]
        else:
            waters += parts
    waters = [p for p in _polys(unary_union(waters)) if p.area > PUDDLE] if waters else []
    w.water = shapely.make_valid(unary_union(waters + w.pools)) if waters + w.pools else Polygon()

    for kind in ("land_use", "land"):
        for r in raw[kind]:
            g = geom(r)
            if g.geom_type.endswith("Polygon"):
                for p in _polys(g.intersection(ext)):
                    w.areas.append(Area(p, r["class"] or r["subtype"], *(dict(r.get("source_tags") or {}).get(k) or "" for k in ("sport", "surface"))))
            elif g.geom_type == "Point" and r["class"] == "tree" and ext.contains(g):
                w.features.append(Feature(g.x, g.y, "tree", dict(r.get("source_tags") or {})))
            elif g.geom_type == "LineString" and r["class"] == "tree_row":
                g = g.intersection(ext)
                w.features += [Feature(q.x, q.y, "tree", dict(r.get("source_tags") or {})) for line in shapely.get_parts(g) if line.geom_type == "LineString"
                               for q in shapely.get_parts(shapely.line_interpolate_point(line, np.arange(1.0, line.length, 8.0)))]
    for r in raw["infrastructure"]:
        g = geom(r)
        if g.geom_type == "Point" and ext.contains(g):
            w.features.append(Feature(g.x, g.y, r["class"] or "", dict(r.get("source_tags") or {})))
        elif r["class"] == "parking" and ((r.get("level") or 0) < 0 or dict(r.get("source_tags") or {}).get("parking") in ("underground", "rooftop")):
            continue                                         # courtyards and parks lie on top of these
        elif g.geom_type.endswith("Polygon") and r["class"] in ("parking", "pier", "platform"):
            w.areas += [Area(p, r["class"]) for p in _polys(g.intersection(ext))]
        elif g.geom_type == "LineString" and r["class"] in ("fence", "hedge", "wall", "city_wall", "retaining_wall"):
            w.barriers += [(p, r["class"], dict(r.get("source_tags") or {})) for p in shapely.get_parts(g.intersection(ext)) if p.geom_type == "LineString" and p.length > 1]
    add_signs(w, osm.signs(w.bbox))

    source = lambda r: [(*(x["between"] or (0.0, 1.0)), int(x["record_id"][1:].split("@")[0])) for x in r["sources"] or []
                        if x["dataset"] == "OpenStreetMap" and re.match(r"w\d+@", x["record_id"] or "")]
    streets = [r for r in raw["segment"] if r["subtype"] == "road" and r["class"] in lanes.MAIN]
    beyond = _beyond(w, streets, cache, release)
    try:
        tags = osm.way_tags({i for r in (*streets, *beyond) for *_, i in source(r)}, cache, progress)
    except (OSError, ValueError, zlib.error):                # without them the lanes are guessed
        tags = {}
        progress("Lane data could not be downloaded, lanes are estimated", 0.94)
    def roads_of(r) -> list[Road]:
        c = r["class"] or "unknown"
        width = _rule(r["width_rules"], "value") or ROAD_WIDTH.get(c, 5.0)
        oneway = any(a.get("access_type") == "denied" and (a.get("when") or {}).get("heading") == "backward"
                     and not a["when"].get("mode") for a in r["access_restrictions"] or [])
        if oneway and not r["width_rules"] and c not in ("service", "motorway"):
            width *= 0.75
        base = Road(r["id"], np.asarray(geom(r).coords)[:, :2], c, float(width), max(1, round(width / 3.6)), oneway,
                    (r["names"] or {}).get("primary") or "", r["subclass"] or "",
                    surface=_rule(r["road_surface"], "value") or "", connectors=[(x["connector_id"], float(x["at"])) for x in r["connectors"] or []])
        if r["width_rules"]:
            base.tags["width"] = str(width)
        english = dict((r["names"] or {}).get("common") or {}).get("en")
        if english:
            base.tags["name:en"] = english
        limit = _rule(r.get("speed_limits"), "max_speed")
        base.speed = (int(limit["value"]), limit["unit"]) if limit and limit.get("value") else None
        return _split_by_rules(base, r["road_flags"], r["level_rules"], [(a, b, tags.get(i, {})) for a, b, i in source(r)] if c in lanes.MAIN else ())

    for r in raw["segment"]:
        if r["subtype"] == "road":
            w.roads += roads_of(r)
    around = [q for r in beyond for q in roads_of(r)]

    use = [a for a in w.areas if a.cls in ("industrial", "commercial", "retail", "residential", *CAMPUS)]
    tree = shapely.STRtree([a.poly for a in use]) if use else None
    parts: dict[str, list] = {}
    for r in raw["building_part"]:
        if not r["is_underground"]:
            parts.setdefault(r["building_id"], []).append(r)
    for r in raw["building"]:
        if r["is_underground"]:
            continue
        for p in _polys(geom(r)):
            if p.area < 6 or not ext.contains(p):
                continue
            hit = tree.query(p.representative_point(), predicate="within") if tree is not None else []
            zones = {use[i].cls for i in hit}
            on = next((c for c in CAMPUS if c in zones), use[hit[0]].cls if len(hit) else "")
            kind = _kind(r, p.area, on)
            known = r["height"] is not None or r["num_floors"] is not None
            floors = r["num_floors"] or (max(1, round(r["height"] / 3.3)) if r["height"] else 1 if on in CAMPUS and p.area < 500 else DEFAULT_FLOORS[kind])
            height = r["height"] or floors * 3.3
            whole = Building(
                r["id"], p, float(np.clip(height, 2.4, 600)), int(floors), kind, known, r["roof_shape"] or "",
                r["facade_color"] or "", r["facade_material"] or "", r["roof_color"] or "",
                float(r["min_height"] or (r["min_floor"] or 0) * 3.3), (r["names"] or {}).get("primary") or "", float(r["roof_height"] or 0),
                cls=r["class"] or "", known=bool(r["class"] or r["subtype"]), counted=bool(r["num_floors"]),
                trade=r["class"] in TRADE or bool(len(hit)) and use[hit[0]].cls == "retail")
            w.buildings += _in_parts(whole, [(q, [g for g in _polys(geom(q)) if g.area > 4 and ext.contains(g)]) for q in parts.get(r["id"], ())])
    access.settle(w)
    lanes.assign(w, around)
    rail.load(w, [r for r in raw["segment"] if r["subtype"] == "rail"], raw["infrastructure"], geom)
    rail.join(w)
    places.load(w, raw["place"])
    progress("Measuring heights", 1.0)
    lidar.fill(w, cache)
    measured.fill(w, cache)
    aerial.fill(w, cache)
    progress("Looking at street photos", 1.0)
    panorama.fill(w, cache)
    ages.settle(w)
    stadiums.find(w, cache, vars(w).pop("_photo", None))
    special.find(w, [(geom(r), r["class"] or "", r.get("height"), dict(r.get("source_tags") or {})) for r in raw["infrastructure"]])


def _beyond(w: World, streets, cache: Path, release: str, reach=1300.0) -> list[dict]:
    """Rows of the map's main streets where they go on outside of it: their lanes are often counted only there."""
    name = lambda r: (r["names"] or {}).get("primary")
    names = {name(r) for r in streets if lanes.MAIN[r["class"]] >= 2} - {None}
    if not names:
        return []
    dx, dy = reach / w.kx, reach / M_LAT
    try:
        rows = overture.fetch("segment", (w.bbox[0] - dx, w.bbox[1] - dy, w.bbox[2] + dx, w.bbox[3] + dy), cache, release)
    except OSError:
        return []
    known = {r["id"] for r in streets}
    return [r for r in rows if r["subtype"] == "road" and r["class"] in lanes.MAIN and name(r) in names and r["id"] not in known]


def finalize_heights(w: World) -> None:
    """Shift the terrain so the main water body (or a low inland datum) is at z = 0 and find inland lake levels."""
    x, y = w.grid_points()
    bodies = []
    for p in _polys(w.water):
        x0, y0, x1, y1 = p.bounds
        i = np.nonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
        inside = shapely.contains_xy(p, x[i], y[i])
        if inside.sum() > 3:
            z = w.dem[i][inside]
        else:
            z = np.atleast_1d(w.height(p.representative_point().x, p.representative_point().y))
        bodies.append((p, float(np.median(z)), float(np.ptp(np.percentile(z, (10, 90))))))
    main = max(bodies, key=lambda b: b[0].area, default=None)
    share = main[0].area / w.extent.area if main else 0       # a pond is no sea: it gets shallow water of its own
    if share > 0.12 or share > 0.015 and main[0].distance(w.extent.exterior) < 1:
        w.z_shift = -main[1]
    else:
        main, w.z_shift = None, 4.0 - float(w.dem.min())
    w.dem = w.dem + w.z_shift
    if w.city:
        w.city = w.city[0] + w.z_shift, w.city[1]
    w.lakes = []
    for p, level, spread in bodies:
        level += w.z_shift
        if main and (p is main[0] or level < 1.5):
            continue
        w.lakes.append((p, level - 0.3 if spread < 1.5 else None))


def load(lat: float, lon: float, size: float, cache: Path, progress=lambda *_: None, place: str = "") -> World:
    from . import nature, parcels, terrain, turns  # need the classes above
    from .blocks import tidy
    w = World.around(lat, lon, tidy(size))
    w.place = place
    load_vectors(w, cache, progress=progress)
    progress("Downloading tree heights", 0.94)
    nature.fill(w, cache)
    parcels.fill(w, cache)
    progress("Downloading elevation", 0.95)
    load_dem(w, cache)
    finalize_heights(w)
    turns.clear(w)
    terrain.grade(w)
    return w
