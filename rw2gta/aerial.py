"""Real roof colours from the aerial photos that governments publish.

Every service here is open to everybody without a key. A photo is only measured, never put on the map: every roof gets the
closest of our own materials. To add a country: add its service to SERVICES and look at a few roofs beside the photo.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import math
import urllib.parse
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from . import lots, overture, pavements
from .facades import ROOFS
from .world import STREETS, World

PIXEL = 0.5                                                  # metres
MOST = 2000                                                  # pixels a service draws at once
HAZE = 1.9                                                   # photos from high up are paler than the roofs
ROAD = 122.0                                                 # how bright asphalt is in our own colours

# country: [(kind, address, layer, (west, south, east, north) or None, credit)]
_US = "https://imagery.nationalmap.gov/arcgis/rest/services/%s/ImageServer/exportImage"      # both show the same, the second is often down
SERVICES = {
    "US": [("arcgis", _US % name, "", None, "USDA NAIP / USGS") for name in ("USGSNAIPPlus", "USGSNAIPImagery")],
    "FR": [("wms", "https://data.geopf.fr/wms-r", "ORTHOIMAGERY.ORTHOPHOTOS", None, "IGN BD ORTHO (Licence Ouverte 2.0)")],
    "NL": [("wms", "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR", None, "opendata.beeldmateriaal.nl (CC BY 4.0)")],
    "ES": [("wms", "https://www.ign.es/wms-inspire/pnoa-ma", "OI.OrthoimageCoverage", None, "PNOA, scne.es")],
    "CH": [("wms", "https://wms.geo.admin.ch/", "ch.swisstopo.swissimage", None, "swisstopo")],
    "CZ": [("arcgis", "https://ags.cuzk.gov.cz/arcgis1/rest/services/ORTOFOTO/MapServer/export", "", None, "CUZK - on-line")],
    "BE": [("wms", "https://geo.api.vlaanderen.be/OMWRGBMRVL/wms", "Ortho", (2.5, 50.68, 5.95, 51.51), "Digitaal Vlaanderen")],
    "AT": [("tiles", "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg", "", None, "basemap.at (CC BY 4.0)")],
    "JP": [("tiles", "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", "", None, "GSI Japan")],
    "DE": [("wms", "https://gdi.berlin.de/services/wms/truedop_2024", "truedop_2024", (13.08, 52.33, 13.77, 52.68), "Geoportal Berlin"),
           ("wms", "https://geoservices.bayern.de/od/wms/dop/v1/dop20", "by_dop20c", (8.97, 47.27, 13.84, 50.57), "Bayerische Vermessungsverwaltung"),
           ("wms", "https://owsproxy.lgl-bw.de/owsproxy/ows/WMS_LGL-BW_ATKIS_DOP_20_C", "IMAGES_DOP_20_RGB", (7.5, 47.53, 10.5, 49.8), "LGL Baden-Wuerttemberg"),
           ("wms", "https://opendata.lgln.niedersachsen.de/doorman/noauth/dop_wms", "ni_dop20", (6.6, 51.29, 11.6, 53.9), "LGLN Niedersachsen")],
}


def _wms(url, layer, box, wide, high):
    new = "geopf" in url                                     # France refuses the old version, the Netherlands the new one
    ask = {"SERVICE": "WMS", "VERSION": "1.3.0" if new else "1.1.1", "REQUEST": "GetMap", "LAYERS": layer, "STYLES": "",
           "CRS" if new else "SRS": "CRS:84" if new else "EPSG:4326",
           "BBOX": ",".join(map(repr, box)), "WIDTH": wide, "HEIGHT": high, "FORMAT": "image/jpeg"}
    return f"{url}?{urllib.parse.urlencode(ask)}"


def _arcgis(url, layer, box, wide, high):
    ask = {"bbox": ",".join(map(repr, box)), "bboxSR": 4326, "imageSR": 3857,      # in degrees the server stretches the box to the shape of the picture
           "size": f"{wide},{high}", "format": "jpg", "f": "image"}
    return f"{url}?{urllib.parse.urlencode(ask)}"


def _image(raw: bytes) -> Image.Image:
    if raw[:2] != b"\xff\xd8" and raw[:4] != b"\x89PNG":
        raise OSError("no picture: " + raw[:80].decode("latin-1"))
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _drawn(ask, url, layer, box) -> Image.Image:
    """The box from a service that draws any window, in pieces small enough for it."""
    x0, y0, x1, y1 = box
    wide, high = (max(64, round(v)) for v in ((x1 - x0) * 111_320 * math.cos(math.radians(y0)) / PIXEL, (y1 - y0) * 111_320 / PIXEL))
    nx, ny = math.ceil(wide / MOST), math.ceil(high / MOST)
    w, h = wide // nx, high // ny
    out = Image.new("RGB", (w * nx, h * ny))
    part = lambda k: _image(overture._get(ask(url, layer, (x0 + (x1 - x0) * (k % nx) / nx, y1 - (y1 - y0) * (k // nx + 1) / ny,
                                                           x0 + (x1 - x0) * (k % nx + 1) / nx, y1 - (y1 - y0) * (k // nx) / ny), w, h)))
    with cf.ThreadPoolExecutor(4) as pool:
        for k, got in enumerate(pool.map(part, range(nx * ny))):
            out.paste(got, (k % nx * w, k // nx * h))
    return out


def _tiled(url, box, zoom=18) -> Image.Image:
    """The box from web map tiles. Over so few kilometres the projection is as good as linear."""
    n = 2 ** zoom
    col = lambda lon: (lon + 180) / 360 * n
    row = lambda lat: (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    a, b, c, d = col(box[0]), row(box[3]), col(box[2]), row(box[1])
    xs, ys = range(int(a), int(c) + 1), range(int(b), int(d) + 1)
    out, spots = Image.new("RGB", (256 * len(xs), 256 * len(ys))), [(x, y) for x in xs for y in ys]
    with cf.ThreadPoolExecutor(8) as pool:
        for (x, y), raw in zip(spots, pool.map(lambda q: overture._get(url.format(z=zoom, x=q[0], y=q[1])), spots)):
            out.paste(_image(raw), ((x - xs[0]) * 256, (y - ys[0]) * 256))
    return out.crop([round(v * 256) for v in (a - xs[0], b - ys[0], c - xs[0], d - ys[0])])


def picture(w: World, cache: Path) -> np.ndarray | None:
    """The photo of a place as uint8 [row, column, rgb], first row in the north, or None where there is none."""
    x0, y0, x1, y1 = w.bbox
    country = w.country or ("US" if -125 < x0 < -66.9 and 24.4 < y0 < 49 else "")
    store = cache / ("photo2_" + "_".join(f"{v:.5f}" for v in w.bbox) + ".jpg")
    for kind, url, layer, area, credit in SERVICES.get(country, ()):
        if area and not (area[0] <= x0 and area[1] <= y0 and x1 <= area[2] and y1 <= area[3]):
            continue
        if not store.is_file():
            try:
                got = _tiled(url, w.bbox) if kind == "tiles" else _drawn(_wms if kind == "wms" else _arcgis, url, layer, w.bbox)
            except OSError as error:                         # another service may cover it as well
                print("no aerial photo:", error)
                continue
            if np.asarray(got.resize((64, 64))).std() < 6:   # nothing but white: outside of the state
                continue
            got.save(store, quality=88)
        w.credits.append(credit)
        return np.asarray(Image.open(store).convert("RGB"))
    return None


def _inside(w: World, img, polys):
    """(polygon index, rgb) of the pixels in every polygon."""
    h, wide = img.shape[:2]
    at, rgb = [], []
    for i, p in enumerate(polys):
        if p.is_empty:
            continue
        a, b, c, d = p.bounds
        j = np.arange(max(int((a + w.half_w) / (2 * w.half_w) * wide), 0), min(int((c + w.half_w) / (2 * w.half_w) * wide) + 2, wide))
        k = np.arange(max(int((w.half_h - d) / (2 * w.half_h) * h), 0), min(int((w.half_h - b) / (2 * w.half_h) * h) + 2, h))
        if not len(j) or not len(k):
            continue
        jj, kk = (v.ravel() for v in np.meshgrid(j, k))
        hit = shapely.contains_xy(p, (jj + 0.5) / wide * 2 * w.half_w - w.half_w, w.half_h - (kk + 0.5) / h * 2 * w.half_h)
        rgb.append(img[kk[hit], jj[hit]])
        at.append(np.full(hit.sum(), i))
    return (np.concatenate(at), np.concatenate(rgb).astype(float)) if at else (np.zeros(0, int), np.zeros((0, 3)))


def fill(w: World, cache: Path) -> int:
    """Give buildings without a known roof colour the one in the photo, and find streets without pavements and car parks. Returns how many roofs got one."""
    try:
        img = picture(w, cache)
    except (OSError, ValueError) as error:                   # a nice extra, never a reason to fail
        print("no aerial photo:", error)
        return 0
    if img is None:
        return 0
    pavements.fill(w, img, STREETS)
    lots.fill(w, img)
    lanes = [shapely.LineString(r.line).buffer(max(r.width / 2 - 1.5, 1.0)) for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    _, road = _inside(w, img, lanes)
    if len(road) < 500:
        return 0
    lit = road[(road.sum(1) >= np.percentile(road.sum(1), 30)) & (road[:, 1] < road[:, [0, 2]].max(1) + 12)]
    if len(lit) < 200:
        return 0
    grey = np.median(lit, axis=0)                            # streets are grey: takes haze and tint out of the photo
    cast = np.clip(grey.mean() / grey, 0.95, 1.06) * ROAD / np.clip(grey.mean(), 110, 150)       # some are red brick or lie in blue shade: a little only
    todo = [b for b in w.buildings if not b.roof_color and not b.parent and b.poly.area > 15]
    at, rgb = _inside(w, img, [b.poly.buffer(-min(1.2, 0.12 * b.poly.area ** 0.5)) for b in todo])
    count = 0
    for i, c in enumerate(np.split(rgb, np.searchsorted(at, np.arange(1, len(todo))))):
        plant = c[:, 1] > np.maximum(c[:, 0], c[:, 2]) + 5
        c = c[~plant]
        if len(c) < 10 or plant.mean() > 0.6:                # below a tree
            continue
        light = c.sum(1)                                     # the sunny side, without gutters, windows and white edges
        c = c[(light >= np.percentile(light, 35)) & (light <= np.percentile(light, 85))]
        r, g, b = np.clip(np.median(c, axis=0) * cast, 0, 255).astype(int)
        todo[i].seen_from_above = True
        todo[i].roof_color = f"#{r:02x}{g:02x}{b:02x}"
        count += 1
    return count


def nearest(color, kind: str) -> str:
    """The roof material of a kind that looks most like a photographed colour. Hue counts more than light."""
    haze = 2.6 if kind == "tile" else HAZE                    # clay fades to pink from up there

    def far(rgb):
        a, b = np.array(rgb, float), np.array(color, float)
        tint = lambda v: np.array((v[0] - v[1], v[1] - v[2])) / max(v.mean(), 1.0) * 160
        return 0.35 * abs(a.mean() - b.mean() * 0.86) + float(np.abs(tint(a) - haze * tint(b)).sum())
    return min((k for k, v in ROOFS.items() if v[0] == kind), key=lambda k: far(ROOFS[k][1]))
