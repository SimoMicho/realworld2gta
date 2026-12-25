"""Real property lines, where a public land register gives them away without a key.

Only outlines are asked for, never owners or numbers. Everywhere else `gardens.py` lays out lots by rules. To add a register: put it into
SERVICES or STATES and look at a few blocks with devtools/checks/yards.py. A service that is gone or empty is skipped.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import urllib.parse
import zlib
from pathlib import Path

import numpy as np
import shapely

from . import overture

TILE = 400.0                 # metres, side of one question
DEEPEST = 3                  # a tile with more parcels than a service hands out is quartered this often
PATIENCE = 4                 # failed tiles before a service is given up
NEAR = 60.0                  # tiles this far from any house are not asked for

# (kind, address, layer, most parcels in one answer, credit)
SERVICES = {
    "FR": ("wfs", "https://data.geopf.fr/wfs/ows", "CADASTRALPARCELS.PARCELLAIRE_EXPRESS:parcelle", 5000, "IGN Parcellaire Express (Licence Ouverte 2.0)"),
    "NL": ("wfs", "https://service.pdok.nl/kadaster/kadastralekaart/wfs/v5_0", "kadastralekaart:Perceel", 1000, "Kadaster, Kadastrale kaart (CC BY 4.0)"),
    "CZ": ("arcgis", "https://ags.cuzk.gov.cz/arcgis/rest/services/RUIAN/MapServer/5", "", 0, "CUZK, RUIAN (CC BY 4.0)"),
}
_HOSTED = "https://services{}.arcgis.com/{}/arcgis/rest/services/{}/FeatureServer/{}"
# the United States have one register per state or county: (west, south, east, north), address, credit
STATES = [
    ((-88.27, 41.46, -87.52, 42.16), "https://gis.cookcountyil.gov/traditional/rest/services/parcelHistorical/MapServer/2024", "Cook County, Illinois"),
    ((-87.7, 24.4, -79.9, 31.1), _HOSTED.format(9, "Gh9awoU677aKree0", "Florida_Statewide_Cadastral", 0), "Florida Department of Revenue"),
    ((-84.9, 38.4, -80.5, 42.4), _HOSTED.format(2, "MlJ0G8iWUyC7jAmu", "OhioStatewidePacels_full_view", 0), "State of Ohio"),
    ((-84.4, 33.8, -75.4, 36.6), "https://services.nconemap.gov/secure/rest/services/NC1Map_Parcels/MapServer/1", "NC OneMap"),
    ((-83.7, 36.5, -75.2, 39.5), "https://vginmaps.vdem.virginia.gov/arcgis/rest/services/VA_Base_Layers/VA_Parcels/FeatureServer/0", "Virginia VGIN"),
    ((-88.1, 37.7, -84.7, 41.8), "https://gisdata.in.gov/server/rest/services/Hosted/Parcel_Boundaries_of_Indiana_Current/FeatureServer/0", "State of Indiana"),
    ((-75.6, 38.9, -73.8, 41.4), _HOSTED.format(2, "XVOqAjTOJ5P6ngMu", "Parcels_Composite_NJ_WM", 0), "State of New Jersey"),
    ((-124.9, 45.5, -116.9, 49.1), _HOSTED.format("", "jsIt88o09Q0r1j8h", "Current_Parcels", 0), "State of Washington"),
    ((-73.6, 41.2, -69.8, 42.9), _HOSTED.format(1, "hGdibHYSPO59RG1h", "Massachusetts_Property_Tax_Parcels", 0), "MassGIS"),
    ((-94.7, 33.0, -89.6, 36.5), "https://gis.arkansas.gov/arcgis/rest/services/FEATURESERVICES/Planning_Cadastre/FeatureServer/6", "Arkansas GIS Office"),
    ((-114.1, 36.9, -109.0, 42.1), _HOSTED.format(1, "99lidPhWCzftIe9K", "UtahStatewideParcels", 0), "Utah UGRC"),
    ((-116.1, 44.3, -104.0, 49.1), _HOSTED.format("", "qnjIrwR8z5Izc0ij", "Montana_Cadastral_Framework", 1), "Montana State Library"),
    ((-104.1, 45.9, -96.5, 49.1), _HOSTED.format(1, "GOcSXpzwBHyk2nog", "NDGISHUB_Parcels", 0), "North Dakota GIS Hub"),
    ((-71.2, 42.9, -66.9, 47.5), _HOSTED.format(1, "RbMX0mRVOFNTdLzd", "Maine_Parcels_Organized_Towns", 10), "Maine GeoLibrary"),
    ((-75.8, 38.4, -75.0, 39.9), "https://enterprise.firstmap.delaware.gov/arcgis/rest/services/PlanningCadastre/DE_StateParcels/FeatureServer/0", "Delaware FirstMap"),
    ((-73.8, 40.9, -71.7, 42.1), _HOSTED.format(3, "3FL1kr7L4LvwA2Kb", "Connecticut_State_Parcel_Layer_2023", 0), "State of Connecticut"),
    ((-73.5, 42.7, -71.4, 45.1), _HOSTED.format(1, "BkFxaEFNwHqX3tAw", "FS_VCGI_VTPARCELS_WM_NOCACHE_v2", 1), "Vermont VCGI"),
    ((-111.1, 40.9, -104.0, 45.1), _HOSTED.format(3, "r0iJ85SKZ4zAzz3P", "Wyoming_Parcels_for_2026", 0), "State of Wyoming"),
    ((-82.7, 37.1, -77.7, 40.7), "https://services.wvgis.wvu.edu/arcgis/rest/services/Planning_Cadastre/WV_Parcels/MapServer/0", "West Virginia GIS"),
]


TRY_STATES = False           # nobody has seen an answer of these yet, so no map depends on them


def sources(w) -> list[tuple]:
    """The registers that may know this place."""
    country = getattr(w, "country", "")
    if country in SERVICES:
        return [SERVICES[country]]
    if not TRY_STATES or country not in ("", "US"):
        return []
    x, y = w.lon0, w.lat0
    return [("arcgis", url, "", 0, credit) for (a, b, c, d), url, credit in STATES if a < x < c and b < y < d]


def _question(kind, url, layer, most, box) -> str:
    a, b, c, d = (f"{v:.7f}" for v in box)
    if kind == "wfs":
        ask = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": layer, "COUNT": most, "OUTPUTFORMAT": "application/json",
               "SRSNAME": "EPSG:4326", "BBOX": f"{b},{a},{d},{c},{'' if 'pdok' in url else 'urn:ogc:def:crs:'}EPSG:{'' if 'pdok' in url else ':'}4326"}
        return f"{url}?{urllib.parse.urlencode(ask, safe=':,/')}"
    ask = {"where": "1=1", "geometry": f"{a},{b},{c},{d}", "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
           "spatialRel": "esriSpatialRelIntersects", "outFields": "", "returnGeometry": "true", "geometryPrecision": 7, "f": "geojson"}
    return f"{url}/query?{urllib.parse.urlencode(ask, safe=':,=')}"


def read(raw: bytes, most: int) -> tuple[list, bool]:
    """Outlines in an answer and whether there were more than it could hold."""
    data = json.loads(raw)
    if "features" not in data:
        raise ValueError("no parcels: " + raw[:120].decode("utf-8", "replace"))
    cut = data.get("exceededTransferLimit") or (data.get("properties") or {}).get("exceededTransferLimit")
    shapes = [shapely.geometry.shape(f["geometry"]) for f in data["features"] if f.get("geometry")]
    return shapes, bool(cut) or bool(most) and len(data["features"]) >= most


def _tile(source, box, cache, deep=0) -> list:
    url = _question(*source[:4], box)
    store = cache / f"parcels_{zlib.crc32(url.encode()):08x}_{zlib.adler32(url.encode()):08x}.json"
    if store.is_file():
        raw = store.read_bytes()
    else:
        raw = overture._get(url)
    shapes, more = read(raw, source[3])
    if not store.is_file():
        store.write_bytes(raw)
    if not more or deep >= DEEPEST:
        return shapes
    a, b, c, d = box
    x, y = (a + c) / 2, (b + d) / 2
    return [s for q in ((a, b, x, y), (x, b, c, y), (a, y, x, d), (x, y, c, d)) for s in _tile(source, q, cache, deep + 1)]


def fill(w, cache: Path) -> int:
    """Set `w.parcels` to the property outlines around the houses in local metres. Returns how many there are."""
    w.parcels = []
    homes = [b.poly for b in w.buildings]
    if not homes:
        return 0
    nx, ny = math.ceil(2 * w.half_w / TILE), math.ceil(2 * w.half_h / TILE)
    x, y = np.linspace(-w.half_w, w.half_w, nx + 1), np.linspace(-w.half_h, w.half_h, ny + 1)
    boxes = np.array([shapely.box(x[i], y[j], x[i + 1], y[j + 1]) for i in range(nx) for j in range(ny)], object)
    used = np.unique(shapely.STRtree(boxes).query(np.array(homes, object), predicate="dwithin", distance=NEAR)[1])
    from .world import M_LAT
    ask = [(w.lon0 + a / w.kx, w.lat0 + b / M_LAT, w.lon0 + c / w.kx, w.lat0 + d / M_LAT) for a, b, c, d in shapely.bounds(boxes[used])]
    for source in sources(w):
        failed, found = [], []

        def one(box):
            if len(failed) >= PATIENCE:
                return []
            try:
                return _tile(source, box, cache)
            except (OSError, ValueError, KeyError, TypeError) as error:
                failed.append(error)
                return []

        first = one(ask[0])                                  # is anybody there at all?
        if failed:
            print("no property lines:", failed[0])
            continue
        with cf.ThreadPoolExecutor(6) as pool:
            found = first + [s for got in pool.map(one, ask[1:]) for s in got]
        w.parcels = _clean(found, w)
        if w.parcels:
            w.credits.append("property lines: " + source[4])
            return len(w.parcels)
    return 0


def _clean(shapes, w) -> list:
    """Every parcel once, valid, in local metres."""
    from .world import M_LAT
    if not shapes:
        return []
    local = shapely.transform(shapely.force_2d(np.array(shapes, object)), lambda c: np.column_stack(((c[:, 0] - w.lon0) * w.kx, (c[:, 1] - w.lat0) * M_LAT)))
    local = shapely.make_valid(local)
    seen, out = set(), []
    for g in shapely.get_parts(local):                       # an estate in several pieces is several gardens
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon" or p.area < 4:
                continue
            c = p.centroid
            key = (round(c.x, 1), round(c.y, 1), round(p.area))
            if key not in seen:
                seen.add(key)
                out.append(p.simplify(0.15))
    return out


def lots(parcels, houses, hard) -> list:
    """The land of every house, or None: the parcel it stands on and the empty ones that belong to it.

    Registers often draw a house and its garden as two parcels, or cut a garden in strips. An empty parcel goes to the neighbour
    with the longest common border. Streets, squares and fields go to nobody. The second value is how many houses share a lot."""
    none = [(None, 0)] * len(houses)
    if not parcels or not houses:
        return none
    ground = shapely.set_precision(np.array(parcels, object), 0.01)              # neighbours meet on the same points
    homes = shapely.set_precision(np.array(houses, object), 0.01)
    tree = shapely.STRtree(ground)
    i, k = tree.query(homes, predicate="intersects")
    part = shapely.area(shapely.intersection(homes[i], ground[k])) / shapely.area(homes[i])
    base = {}
    for a, b, s in zip(i.tolist(), k.tolist(), part.tolist()):
        if s > base.get(a, (0, 0))[0]:
            base[a] = (s, b)
    base = {a: b for a, (s, b) in base.items() if s > 0.6}
    people: dict[int, list] = {}
    for a, b in base.items():
        people.setdefault(b, []).append(a)
    sizes = shapely.area(ground)
    pave = shapely.STRtree(shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.make_valid(hard))))       # small pieces, quick to compare
    a, b = pave.query(ground, predicate="intersects")
    paved = np.bincount(a, shapely.area(shapely.intersection(ground[a], pave.geometries[b])), len(ground))
    streets = {k for k in range(len(ground)) if k not in people and (sizes[k] > 1500 or paved[k] > 0.25 * sizes[k])}
    joined = {k: [ground[k]] for k in people}
    for _ in range(2):                                       # twice: a strip behind a strip
        free = [k for k in range(len(ground)) if k not in people and k not in streets]
        owners = list(joined)
        shapes = np.array([shapely.union_all(joined[o]) for o in owners], object)
        near = shapely.STRtree(shapes) if owners else None
        for k in free:
            best, most = None, 3.0
            around = ground[k].buffer(0.3)
            for j in near.query(around, predicate="intersects"):
                if sum(p.area for p in joined[owners[j]]) + sizes[k] > 3000:
                    continue
                edge = shapes[j].boundary.intersection(around).length
                if edge > most:
                    best, most = owners[j], edge
            if best is not None:
                joined[best].append(ground[k])
                streets.add(k)                               # taken
    whole = {}
    for k, parts in joined.items():
        g = shapely.union_all([p.buffer(0.1, join_style="mitre") for p in parts]).buffer(-0.1, join_style="mitre") if len(parts) > 1 else parts[0]
        whole[k] = shapely.make_valid(shapely.set_precision(g, 0.01))
    return [(whole[base[a]], len(people[base[a]])) if a in base else (None, 0) for a in range(len(houses))]
