"""Location data model: projects Overture vectors and elevation into local metres.

Local frame: x east, y north, metres, origin at the bbox centre. Heights are metres
above the map's water level after `World.z_shift` is applied, so sea level is z = 0
(the height of GTA V's ocean).
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely import wkb
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from . import overture

M_LAT = 111_320.0
# carriageway width in metres by Overture road class
ROAD_WIDTH = {
    "motorway": 15.0, "trunk": 13.0, "primary": 12.0, "secondary": 11.0, "tertiary": 9.5,
    "residential": 8.0, "unclassified": 7.5, "living_street": 6.0, "service": 4.5,
    "pedestrian": 5.0, "track": 3.0, "footway": 1.8, "path": 1.5, "cycleway": 2.2, "steps": 1.8,
    "bridleway": 1.8, "unknown": 5.0,
}
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential",
            "unclassified", "living_street", "service"}
STREETS = DRIVABLE - {"service", "motorway"}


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


@dataclasses.dataclass
class Area:
    poly: Polygon
    cls: str


@dataclasses.dataclass
class Feature:
    x: float
    y: float
    cls: str


class World:
    def __init__(self, bbox, half_w, half_h):
        self.bbox, self.half_w, self.half_h = bbox, half_w, half_h
        self.lon0, self.lat0 = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        self.kx = M_LAT * math.cos(math.radians(self.lat0))
        self.roads: list[Road] = []
        self.buildings: list[Building] = []
        self.areas: list[Area] = []
        self.features: list[Feature] = []
        self.water = Polygon()
        self.place = ""
        self.z_shift = 0.0
        self.dem = np.zeros((2, 2))
        self.dem_step = 1.0
        self.extent = box(-half_w, -half_h, half_w, half_h)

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
        n = self.dem.shape
        fx = np.clip((np.asarray(x, float) + self.half_w) / self.dem_step, 0, n[1] - 1.001)
        fy = np.clip((np.asarray(y, float) + self.half_h) / self.dem_step, 0, n[0] - 1.001)
        i, j = fy.astype(int), fx.astype(int)
        v, u = fy - i, fx - j
        d = self.dem
        return ((d[i, j] * (1 - u) + d[i, j + 1] * u) * (1 - v)
                + (d[i + 1, j] * (1 - u) + d[i + 1, j + 1] * u) * v)


# ---------------------------------------------------------------- elevation

def _tile(z, x, y, cache: Path) -> np.ndarray:
    f = cache / "terrarium" / f"{z}_{x}_{y}.png"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(overture._get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"))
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
    img = np.vstack([np.hstack([_tile(zoom, x, y, cache) for x in range(x0, x1 + 1)]) for y in range(y0, y1 + 1)])
    fx, fy = px - x0 * 256, py - y0 * 256
    j, i = np.floor(fx).astype(int), np.floor(fy).astype(int)
    j, i = np.clip(j, 0, img.shape[1] - 2), np.clip(i, 0, img.shape[0] - 2)
    u, v = (fx - j)[None, :], (fy - i)[:, None]
    g = lambda a, b: img[np.ix_(a, b)]
    h = (g(i, j) * (1 - u) + g(i, j + 1) * u) * (1 - v) + (g(i + 1, j) * (1 - u) + g(i + 1, j + 1) * u) * v
    # source DEMs contain building/tree noise; roads need a smooth base
    w.dem, w.dem_step = _blur(h, 12.0 / step), step


# ---------------------------------------------------------------- vectors

_KINDS = {
    "house": "house", "detached": "house", "semidetached_house": "house", "terrace": "house", "bungalow": "house",
    "residential": "house", "apartments": "apartments", "dormitory": "apartments", "hotel": "apartments",
    "retail": "commercial", "commercial": "commercial", "supermarket": "commercial", "kiosk": "commercial",
    "office": "office", "industrial": "industrial", "warehouse": "industrial", "manufacture": "industrial",
    "factory": "industrial", "hangar": "industrial", "church": "religious", "cathedral": "religious",
    "mosque": "religious", "temple": "religious", "chapel": "religious", "synagogue": "religious",
    "garage": "shed", "garages": "shed", "shed": "shed", "carport": "shed", "roof": "shed", "outbuilding": "shed",
}
_SUB = {"residential": "house", "commercial": "commercial", "industrial": "industrial", "religious": "religious",
        "education": "civic", "civic": "civic", "medical": "civic", "outbuilding": "shed", "transportation": "industrial",
        "entertainment": "commercial", "service": "shed", "military": "industrial", "agricultural": "industrial"}
DEFAULT_FLOORS = {"house": 2, "apartments": 4, "commercial": 2, "office": 5, "industrial": 2, "civic": 3,
                  "religious": 3, "shed": 1}


def _polys(g):
    g = shapely.make_valid(g)
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon)) for p in
            ([p] if isinstance(p, Polygon) else p.geoms)]


def _rule(rows, *path):
    """First value of an Overture linear-referenced rule list, or None."""
    for r in rows or []:
        for p in path:
            r = (r or {}).get(p) if isinstance(r, dict) else None
        if r is not None:
            return r
    return None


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
    return "house" if area < 260 else ("commercial" if area < 1500 else "industrial")


def load_vectors(w: World, cache: Path, release: str | None = None, progress=lambda *_: None) -> None:
    release = release or overture.latest_release()
    ext = w.extent
    raw = {}
    for i, k in enumerate(("segment", "building", "water", "land_use", "land", "infrastructure")):
        progress(f"Downloading {k.replace('_', ' ')} data", i / 6)
        raw[k] = overture.fetch(k, w.bbox, cache, release)
    geom = lambda r: w.project(wkb.loads(bytes(r["geometry"])))

    waters = []
    for r in raw["water"]:
        g = geom(r)
        if r["subtype"] in ("physical", "spring") or (r["class"] or "") in ("swimming_pool",):
            continue
        if g.geom_type.endswith("Polygon"):
            waters.append(shapely.make_valid(g).intersection(ext))
        elif g.geom_type.endswith("LineString") and r["class"] in ("river", "stream", "canal"):
            waters.append(g.buffer({"river": 12, "canal": 7, "stream": 1.5}[r["class"]]).intersection(ext))
    w.water = shapely.make_valid(unary_union(waters)) if waters else Polygon()

    for kind in ("land_use", "land"):
        for r in raw[kind]:
            g = geom(r)
            if g.geom_type.endswith("Polygon"):
                for p in _polys(g.intersection(ext)):
                    w.areas.append(Area(p, r["class"] or r["subtype"]))
            elif g.geom_type == "Point" and r["class"] == "tree" and ext.contains(g):
                w.features.append(Feature(g.x, g.y, "tree"))
    for r in raw["infrastructure"]:
        g = geom(r)
        if g.geom_type == "Point" and ext.contains(g):
            w.features.append(Feature(g.x, g.y, r["class"] or ""))

    for r in raw["segment"]:
        if r["subtype"] != "road":
            continue
        c = r["class"] or "unknown"
        flags = {v for f in r["road_flags"] or [] for v in f["values"]}
        width = _rule(r["width_rules"], "value") or ROAD_WIDTH.get(c, 5.0)
        oneway = any(a.get("access_type") == "denied" and (a.get("when") or {}).get("heading") == "backward"
                     and not a["when"].get("mode") for a in r["access_restrictions"] or [])
        if oneway and not r["width_rules"] and c not in ("service", "motorway"):
            width *= 0.75
        line = geom(r)
        w.roads.append(Road(
            r["id"], np.asarray(line.coords)[:, :2], c, float(width), max(1, round(width / 3.6)), oneway,
            (r["names"] or {}).get("primary") or "", r["subclass"] or "", "is_bridge" in flags,
            "is_tunnel" in flags, int(_rule(r["level_rules"], "value") or 0),
            [(x["connector_id"], float(x["at"])) for x in r["connectors"] or []]))

    use = [a for a in w.areas if a.cls in ("industrial", "commercial", "retail", "residential")]
    tree = shapely.STRtree([a.poly for a in use]) if use else None
    for r in raw["building"]:
        if r["is_underground"]:
            continue
        for p in _polys(geom(r)):
            if p.area < 6 or not ext.contains(p):
                continue
            hit = tree.query(p.representative_point(), predicate="within") if tree is not None else []
            kind = _kind(r, p.area, use[hit[0]].cls if len(hit) else "")
            known = r["height"] is not None or r["num_floors"] is not None
            floors = r["num_floors"] or (max(1, round(r["height"] / 3.3)) if r["height"] else DEFAULT_FLOORS[kind])
            height = r["height"] or floors * 3.3
            w.buildings.append(Building(
                r["id"], p, float(np.clip(height, 2.4, 600)), int(floors), kind, known, r["roof_shape"] or "",
                r["facade_color"] or "", r["facade_material"] or "", r["roof_color"] or "",
                float(r["min_height"] or 0), (r["names"] or {}).get("primary") or ""))


def finalize_heights(w: World) -> None:
    """Shift the terrain so the main water body (or a low inland datum) sits at z = 0."""
    ys, xs = np.mgrid[0:w.dem.shape[0], 0:w.dem.shape[1]]
    pts_x, pts_y = xs * w.dem_step - w.half_w, ys * w.dem_step - w.half_h
    inwater = shapely.contains_xy(w.water, pts_x, pts_y) if not w.water.is_empty else np.zeros(xs.shape, bool)
    if inwater.sum() > 0.02 * inwater.size:
        w.z_shift = -float(np.median(w.dem[inwater]))
    else:
        w.z_shift = 4.0 - float(w.dem.min())
    w.dem = w.dem + w.z_shift
    if inwater.any():
        d = shapely.distance(w.water.boundary, shapely.points(pts_x, pts_y))
        w.dem = np.where(inwater, np.minimum(w.dem, 1.2) - np.minimum(1.2 + d * 0.25, 12.0),
                         np.maximum(w.dem, np.minimum(1.5, 0.4 + d * 0.1)))


def load(lat: float, lon: float, size: float, cache: Path, progress=lambda *_: None, place: str = "") -> World:
    w = World.around(lat, lon, size)
    w.place = place
    load_vectors(w, cache, progress=progress)
    progress("Downloading elevation", 0.95)
    load_dem(w, cache)
    finalize_heights(w)
    return w
