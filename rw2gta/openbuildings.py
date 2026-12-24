"""Building heights in Africa, South and South-East Asia and Latin America, where the worldwide atlas reads dense towns far too low.

Google's Open Buildings 2.5D Temporal Dataset (Sirko et al. 2023, CC BY 4.0) estimates from Sentinel-2 how high the buildings stand
above the ground, as pictures with pixels of half a metre. They sit in a public bucket. The app ships `assets/index/openbuildings.json`
(made by tools/index_openbuildings.py), which says which list of tiles belongs to which part of the world.
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np

from . import raster

STORE = "https://storage.googleapis.com/open-buildings-temporal-data/v1/"
INDEX = Path(__file__).parent / "assets" / "index" / "openbuildings.json"
SPAN = 12500.0                                               # metres along a side of one file
PIXEL = 0.5
HEIGHT = 1                                                   # the band; 0 counts buildings, 2 says how likely one is


def utm(lon, lat, zone: int, south: bool):
    """WGS84 degrees to metres of a UTM zone, good to a centimetre inside the zone."""
    lat, k0, a, f = np.radians(lat), 0.9996, 6378137.0, 1 / 298.257223563
    n = f / (2 - f)
    big = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    alpha = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    e = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(lat)) - e * np.arctanh(e * np.sin(lat)))
    d = np.radians(np.asarray(lon, float) - (zone * 6 - 183))
    xi, eta = np.arctan2(t, np.cos(d)), np.arcsinh(np.sin(d) / np.hypot(t, np.cos(d)))
    x = eta + sum(c * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j, c in enumerate(alpha, 1))
    y = xi + sum(c * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j, c in enumerate(alpha, 1))
    return 500_000 + k0 * big * x, (10_000_000 if south else 0) + k0 * big * y


@functools.lru_cache(1)
def _index():
    return json.loads(INDEX.read_text())


def _files(zone, south, x0, y0, x1, y1, cache):
    """Tiles that touch a box in UTM metres: (web address, west, north)."""
    out = {}
    for name, code, a, b, c, d in _index():
        if code != (32700 if south else 32600) + zone or x1 < a or x0 > c or y1 < b or y0 > d:
            continue
        tiles = json.loads(raster._load(STORE + "manifests/" + name, None, cache))
        root = tiles["uriPrefix"].replace("gs://", "https://storage.googleapis.com/")
        for t in (s for group in tiles["tilesets"] for s in group["sources"]):
            west, north = t["affineTransform"]["translateX"], t["affineTransform"]["translateY"]
            if west < x1 and west + SPAN > x0 and north > y0 and north - SPAN < y1:
                out[root + t["uris"][0]] = (west, north)
    return [(u, *at) for u, at in out.items()]


def load(w, cache: Path):
    """A function (x, y in local metres) -> heights, or None where the dataset has nothing."""
    from .world import M_LAT
    west, low, east, high = w.bbox
    zone, south = int((w.lon0 + 180) // 6) + 1, w.lat0 < 0
    cx, cy = utm(np.array([west, east, west, east]), np.array([low, low, high, high]), zone, south)
    x0, x1, y0, y1 = cx.min() - 5, cx.max() + 5, cy.min() - 5, cy.max() + 5
    parts = []
    for url, left, top in _files(zone, south, x0, y0, x1, y1, cache):
        try:
            t = raster.Tiff(url, cache)
        except raster.Missing:
            continue
        i0, i1 = max(0, int((x0 - left) / PIXEL)), min(t.width, int((x1 - left) / PIXEL) + 1)
        j0, j1 = max(0, int((top - y1) / PIXEL)), min(t.height, int((top - y0) / PIXEL) + 1)
        if i0 < i1 and j0 < j1:
            parts.append((left + i0 * PIXEL, top - j0 * PIXEL, t.window(i0, j0, i1, j1, HEIGHT)))
    if not any((p[2] > 0).any() for p in parts):
        return None

    def height(x, y):
        e, n = utm(w.lon0 + np.asarray(x, float) / w.kx, w.lat0 + np.asarray(y, float) / M_LAT, zone, south)
        out = np.zeros(np.shape(e))
        for left, top, data in parts:
            i, j = np.floor((e - left) / PIXEL).astype(int), np.floor((top - n) / PIXEL).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < data.shape[1]) & (j < data.shape[0])
            out[ok] = np.maximum(out[ok], data[j[ok], i[ok]])
        return out
    return height
