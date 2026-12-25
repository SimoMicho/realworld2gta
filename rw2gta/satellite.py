"""The true colour of open ground, measured in Sentinel-2 satellite pictures (10 m, free, contains modified Copernicus Sentinel data).

The pictures are single-band GeoTIFFs on Amazon's open data (bucket sentinel-cogs), sorted by the squares of the military grid.
One clear day is enough: soil, sand and rock keep their colour."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from . import overture, raster

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
CLEAR = (4, 5, 6, 7, 11)     # plants, soil, water, unclassified, snow: neither cloud nor shadow
YEARS = (2024, 2023)
MONTHS = {True: (5, 9, 4, 10), False: (10, 9, 11, 3)}        # northern half of the globe or not: high sun, no snow, dry season
MOST = 5                     # days looked at before giving up


def utm(lat: float, lon: float, zone: int) -> tuple[float, float]:
    """Metres east and north in a zone of the Universal Transverse Mercator grid (WGS 84)."""
    a, e2, k0 = 6378137.0, 0.00669437999014, 0.9996
    p, q = math.radians(lat), math.radians(lon - (zone * 6 - 183))
    ep2 = e2 / (1 - e2)
    n, t, c, d = a / math.sqrt(1 - e2 * math.sin(p) ** 2), math.tan(p) ** 2, ep2 * math.cos(p) ** 2, q * math.cos(p)
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * p - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * p)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * p) - 35 * e2 ** 3 / 3072 * math.sin(6 * p))
    east = 500000 + k0 * n * (d + (1 - t + c) * d ** 3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * d ** 5 / 120)
    north = k0 * (m + n * math.tan(p) * (d * d / 2 + (5 - t + 9 * c + 4 * c * c) * d ** 4 / 24 + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * d ** 6 / 720))
    return east, north + (1e7 if lat < 0 else 0)


def square(lat: float, lon: float) -> tuple[int, str, str]:
    """Zone, band letter and 100 km square of the military grid, as the folders are named."""
    zone = int((lon + 180) // 6) % 60 + 1
    if 56 <= lat < 64 and 3 <= lon < 12:
        zone = 32
    if lat >= 72 and 0 <= lon < 42:
        zone = 31 if lon < 9 else 33 if lon < 21 else 35 if lon < 33 else 37
    east, north = utm(lat, lon, zone)
    band = "CDEFGHJKLMNPQRSTUVWXX"[min(int((lat + 80) // 8), 20)]
    column = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(zone - 1) % 3][int(east // 1e5) - 1]
    row = "ABCDEFGHJKLMNPQRSTUV"[(int(north // 1e5) + (0 if zone % 2 else 5)) % 20]
    return zone, band, column + row


def _days(folder: str, cache: Path):
    """Folders of the least cloudy days, best first."""
    page = raster._load(f"{BUCKET}?list-type=2&delimiter=/&prefix={folder}", None, cache).decode()
    found = []
    for day in re.findall(rf"<Prefix>({re.escape(folder)}[^<]+?)/</Prefix>", page):
        try:
            about = json.loads(raster._load(f"{BUCKET}{day}/{day.rsplit('/', 1)[1]}.json", None, cache))["properties"]
        except (raster.Missing, KeyError, ValueError):
            continue
        if about.get("eo:cloud_cover", 100) < 25:
            found.append((about["eo:cloud_cover"], day, 0 if about.get("earthsearch:boa_offset_applied", True) else 1000))
    return [f[1:] for f in sorted(found)]


def reflectance(w, x, y, cache: Path):
    """Red, green and blue reflectance (0 to 1) at local points, None without a clear day."""
    zone, band, tile = square(w.lat0, w.lon0)
    from .world import M_LAT
    east, north = utm(w.lat0, w.lon0, zone)
    ahead = np.array(utm(w.lat0 + 100 / M_LAT, w.lon0, zone)) - (east, north)        # the grid is turned a little against true north
    up = ahead / 100
    e, n = east + x * up[1] + y * up[0], north - x * up[0] + y * up[1]
    tried = 0
    for year in YEARS:
        for month in MONTHS[w.lat0 >= 0]:
            for day, offset in _days(f"sentinel-s2-l2a-cogs/{zone}/{band}/{tile}/{year}/{month}/", cache):
                if tried == MOST:
                    return None
                at = lambda name: _read(raster.Tiff(f"{BUCKET}{day}/{name}.tif", cache), e, n)
                seen = at("SCL")
                tried += bool((seen > 0).any())              # a pass that missed this corner of the square costs nothing
                if np.isin(seen, CLEAR).mean() > 0.97:
                    return np.stack([np.clip((at(b).astype(float) - offset) / 1e4, 0, 1) for b in ("B04", "B03", "B02")], -1)
    return None


def _read(t, e, n):
    j = np.floor((e - t.corner[0]) / t.step[0]).astype(int)
    i = np.floor((t.corner[1] - n) / t.step[1]).astype(int)
    a = t.window(int(j.min()), int(i.min()), int(j.max()) + 1, int(i.max()) + 1)
    return a[i - i.min(), j - j.min()]


def tones(w, cache: Path) -> dict[str, tuple]:
    """Colours (0 to 255) of the ground between buildings: "bare" and "low" (shrubs and dry grass), where there is enough of it."""
    if w.landcover is None:
        return {}
    x, y = np.meshgrid(np.arange(-w.half_w + 5, w.half_w, 10.0), np.arange(-w.half_h + 5, w.half_h, 10.0))
    seen = reflectance(w, x, y, cache)
    if seen is None:
        return {}
    kind, out = w.landcover.value(x, y), {}
    for name, classes in (("bare", (60,)), ("low", (20, 30))):
        mask = np.isin(kind, classes)
        if mask.sum() >= 20:
            light = np.clip(np.median(seen[mask], 0) * 1.3, 0.004, 0.8)          # as bright as the game's own ground
            out[name] = tuple(float(v) for v in 255 * (1.055 * light ** (1 / 2.4) - 0.055))
    return out
