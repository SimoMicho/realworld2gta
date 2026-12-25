"""Free worldwide pictures of the ground: tree heights, land cover and elevation, read a few tiles at a time.

All three are tiled, deflate-compressed GeoTIFFs in public buckets, so a place needs a few hundred kilobytes of files that
are hundreds of megabytes long. Only what these files use is supported: bands one after the other, no old-style LZW or JPEG.

- Tree canopy height, about 1 m, Meta and World Resources Institute (CC BY 4.0)
- ESA WorldCover 2021, 10 m land cover (CC BY 4.0)
- Copernicus DEM GLO-30, 30 m, measured from above (free licence with credit)
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import math
import struct
import urllib.error
import zlib
from functools import partial
from pathlib import Path

import numpy as np

from . import overture

CANOPY = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{}.tif"
COVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}{}_Map.tif"
DEM30 = "https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
CODES = {1: "B", 3: "H", 4: "I", 11: "f", 12: "d", 16: "Q"}
EARTH = 20037508.342789244


class Missing(Exception):
    """There is no such file, for instance because the square is all sea."""


def _load(url: str, rng, cache: Path) -> bytes:
    """A byte range of a remote file, kept on disk."""
    f = cache / "raster" / (hashlib.sha1(f"{url}|{rng}".encode()).hexdigest()[:24] + ".bin")
    if f.exists():
        return f.read_bytes()
    try:
        data = overture._get(url, rng)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            raise Missing(url) from e
        raise
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix(f".{id(data)}")
    part.write_bytes(data)
    part.replace(f)
    return data


class Tiff:
    """The full-size picture of one tiled GeoTIFF."""

    def __init__(self, url: str, cache: Path):
        self.url, self.cache = url, cache
        head = _load(url, (0, 65535), cache)
        self.e = e = "<" if head[:2] == b"II" else ">"
        big = struct.unpack_from(e + "H", head, 2)[0] == 43
        at = struct.unpack_from(e + ("Q" if big else "I"), head, 8 if big else 4)[0]
        count = struct.unpack_from(e + ("Q" if big else "H"), head, at)[0]
        self.tags = {}
        for i in range(count):
            p = at + (8 if big else 2) + i * (20 if big else 12)
            tag, kind = struct.unpack_from(e + "HH", head, p)
            n = struct.unpack_from(e + ("Q" if big else "I"), head, p + 4)[0]
            size, value = SIZES.get(kind, 1) * n, p + (12 if big else 8)
            if kind not in CODES:
                continue
            if size > (8 if big else 4):
                value = struct.unpack_from(e + ("Q" if big else "I"), head, value)[0]
            data = head[value:value + size] if value + size <= len(head) else _load(url, (value, value + size - 1), cache)
            self.tags[tag] = np.frombuffer(data, e + CODES[kind].replace("I", "u4").replace("Q", "u8").replace("H", "u2").replace("B", "u1")
                                           .replace("f", "f4").replace("d", "f8"), n)
        t = self.tags
        self.width, self.height, self.tile = int(t[256][0]), int(t[257][0]), int(t[322][0])
        self.type = np.dtype(e + {(8, 1): "u1", (16, 1): "u2", (16, 2): "i2", (32, 3): "f4"}[int(t[258][0]), int(t.get(339, [1])[0])])
        if int(t[259][0]) not in (8, 32946) or int(t[323][0]) != self.tile:
            raise ValueError("unsupported TIFF: " + url)
        self.step, self.corner = (float(t[33550][0]), float(t[33550][1])), (float(t[33922][3]), float(t[33922][4]))

    def _tile(self, k: int) -> np.ndarray:
        """Internal tile number `k`; with several bands those of the second follow all of the first."""
        n, size = self.tile, int(self.tags[325][k])
        if not size:
            return np.zeros((n, n), self.type)
        raw = zlib.decompress(_load(self.url, (int(self.tags[324][k]), int(self.tags[324][k]) + size - 1), self.cache))
        predictor = int(self.tags.get(317, [1])[0])
        if predictor == 3:                                   # floats: byte planes, each row as differences
            b = np.cumsum(np.frombuffer(raw, "u1").reshape(n, -1), axis=1, dtype="u1")
            planes = b.reshape(n, self.type.itemsize, n).transpose(0, 2, 1)
            return np.ascontiguousarray(planes).view(">f4").reshape(n, n)
        a = np.frombuffer(raw, self.type).reshape(n, n)
        return np.cumsum(a, axis=1, dtype=self.type) if predictor == 2 else a

    def window(self, x0: int, y0: int, x1: int, y1: int, band: int = 0) -> np.ndarray:
        """Pixels [y0, y1) x [x0, x1), clipped to the picture by repeating nothing: outside is zero."""
        out, n, across = np.zeros((y1 - y0, x1 - x0), self.type.newbyteorder("=")), self.tile, -(-self.width // self.tile)
        skip = band * across * -(-self.height // n)
        jobs = [(i, j) for i in range(max(y0, 0) // n, (min(y1, self.height) - 1) // n + 1)
                for j in range(max(x0, 0) // n, (min(x1, self.width) - 1) // n + 1)]
        with cf.ThreadPoolExecutor(6) as pool:
            for (i, j), t in zip(jobs, pool.map(lambda q: self._tile(skip + q[0] * across + q[1]), jobs)):
                a, b, c, d = max(y0, i * n), min(y1, i * n + n, self.height), max(x0, j * n), min(x1, j * n + n, self.width)
                out[a - y0:b - y0, c - x0:d - x0] = t[a - i * n:b - i * n, c - j * n:d - j * n]
        return out


class Picture:
    """Pixels over the map with the way from local metres to them. `value` is nearest, `smooth` bilinear."""

    def __init__(self, data, column, row):
        self.data, self.column, self.row = data, column, row        # functions of local x and of local y

    def crop(self, x0, y0, x1, y1, pad=6) -> "Picture":
        """The pixels around a part of the map; positions stay the same."""
        a, b = np.sort(np.floor(self.row(np.array((y0, y1), float))).astype(int))
        c, d = np.sort(np.floor(self.column(np.array((x0, x1), float))).astype(int))
        i, j = (int(np.clip(v - pad, 0, n - 2)) for v, n in ((a, self.data.shape[0]), (c, self.data.shape[1])))
        return Picture(self.data[i:max(b + pad, i + 2), j:max(d + pad, j + 2)].copy(), partial(_moved, self.column, j), partial(_moved, self.row, i))

    def value(self, x, y):
        i = np.clip(np.floor(self.row(np.asarray(y, float))).astype(int), 0, self.data.shape[0] - 1)
        j = np.clip(np.floor(self.column(np.asarray(x, float))).astype(int), 0, self.data.shape[1] - 1)
        return self.data[i, j]

    def smooth(self, x, y):
        a = self.data
        r, c = (np.clip(f(np.asarray(v, float)) - 0.5, 0, n - 1.001) for f, v, n in ((self.row, y, a.shape[0]), (self.column, x, a.shape[1])))
        i, j = r.astype(int), c.astype(int)
        v, u = r - i, c - j
        return (a[i, j] * (1 - u) + a[i, j + 1] * u) * (1 - v) + (a[i + 1, j] * (1 - u) + a[i + 1, j + 1] * u) * v


# Positions in pixels as functions that can be sent to another process.
def _moved(f, by, v):
    return f(v) - by


def _along(start, per_metre, scale, v):
    return (start + v / per_metre) * scale


def _mercator_row(lat0, per_degree, whole, v):
    return (EARTH - _mercator(lat0 + v / per_degree)) / (2 * EARTH) * whole


def _mosaic(files, px0, py0, px1, py1, width, height, cache):
    """Stitch a window given in pixels of a whole-world grid; `files(i, j)` names the file of a square."""
    out = None
    for i in range(py0 // height, (py1 - 1) // height + 1):
        for j in range(px0 // width, (px1 - 1) // width + 1):
            try:
                t = Tiff(files(i, j), cache)
            except Missing:
                continue
            if t.width != width or t.height != height:
                raise ValueError("unexpected size: " + t.url)
            a, b, c, d = max(py0, i * height), min(py1, i * height + height), max(px0, j * width), min(px1, j * width + width)
            got = t.window(c - j * width, a - i * height, d - j * width, b - i * height)
            if out is None:
                out = np.zeros((py1 - py0, px1 - px0), got.dtype)
            out[a - py0:b - py0, c - px0:d - px0] = got
    return out


def _quadkey(x: int, y: int, zoom: int) -> str:
    return "".join(str((x >> i & 1) + 2 * (y >> i & 1)) for i in range(zoom - 1, -1, -1))


def _mercator(lat):
    return np.arcsinh(np.tan(np.radians(lat))) / math.pi * EARTH


def canopy(w, cache: Path) -> Picture | None:
    """Height of trees in metres, None where there is no such map."""
    from .world import M_LAT
    n, whole = 32768, 32768 * 1024
    col, row = partial(_along, w.lon0 + 180, w.kx, whole / 360), partial(_mercator_row, w.lat0, M_LAT, whole)
    x0, x1, y0, y1 = int(col(-w.half_w)) - 4, int(col(w.half_w)) + 5, int(row(w.half_h)) - 4, int(row(-w.half_h)) + 5
    data = _mosaic(lambda i, j: CANOPY.format(_quadkey(j, i, 10)), x0, y0, x1, y1, n, n, cache)
    if data is None:
        return None
    return Picture(np.where(data > 90, 0, data), partial(_moved, col, x0), partial(_moved, row, y0))       # 255 is "unknown"


def _degrees(w, per: int, pad: int, across: int | None = None):
    """Window and pixel functions on a grid of `per` pixels a degree (`across` along a parallel), counted from 90 N 180 W."""
    from .world import M_LAT
    col, row = partial(_along, w.lon0 + 180, w.kx, across or per), partial(_along, 90 - w.lat0, -M_LAT, per)
    x0, x1, y0, y1 = int(col(-w.half_w)) - pad, int(col(w.half_w)) + pad + 1, int(row(w.half_h)) - pad, int(row(-w.half_h)) + pad + 1
    return (x0, y0, x1, y1), partial(_moved, col, x0), partial(_moved, row, y0)


def _corner(lat: int, lon: int, digits=(2, 3)) -> tuple[str, str]:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):0{digits[0]}d}", f"{'E' if lon >= 0 else 'W'}{abs(lon):0{digits[1]}d}"


def cover(w, cache: Path) -> Picture | None:
    """ESA WorldCover classes: 10 trees, 20 shrubs, 30 grass, 40 crops, 50 built up, 60 bare, 70 snow and ice, 80 water,
    90 wetland, 95 mangroves, 100 moss and lichen, 0 unknown."""
    (x0, y0, x1, y1), col, row = _degrees(w, 12000, 3)
    n = 36000
    data = _mosaic(lambda i, j: COVER.format(*_corner(90 - 3 * (i + 1), 3 * j - 180)), x0, y0, x1, y1, n, n, cache)
    return None if data is None else Picture(data, col, row)


def dem30(w, cache: Path) -> Picture | None:
    """Copernicus elevation in metres above sea level (roofs and tree tops included), None where there is none."""
    south = np.floor(min(abs(w.bbox[1]), abs(w.bbox[3])))    # pixels get wider towards the poles
    if south != np.floor(max(abs(w.bbox[1]), abs(w.bbox[3]))) and south + 1 in (50, 60, 70, 75, 80, 85):
        return None
    wide = 3600 * 2 // next(f for top, f in ((50, 2), (60, 3), (70, 4), (80, 6), (85, 10), (91, 20)) if south < top)
    (x0, y0, x1, y1), col, row = _degrees(w, 3600, 3, wide)
    name = lambda i, j: "Copernicus_DSM_COG_10_{}_00_{}_00_DEM".format(*_corner(89 - i, j - 180))
    data = _mosaic(lambda i, j: DEM30.format(name(i, j)), x0, y0, x1, y1, wide, 3600, cache)
    # their pixels are centred on whole seconds, half a pixel off from the others
    return None if data is None else Picture(data.astype(float), partial(_moved, col, -0.5), partial(_moved, row, -0.5))
