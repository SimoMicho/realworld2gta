"""Real roof colours in the USA, from the government's aerial photos (NAIP, public domain).

The photo is only measured, never put on the map: every roof gets the closest of our own materials.
"""
from __future__ import annotations

import io
import urllib.parse
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from . import overture
from .facades import ROOFS
from .world import World

SERVICE = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
PIXEL = 0.6                                                  # metres
HAZE = 1.9                                                   # photos from high up are paler than the roofs
ROAD = 122.0                                                 # how bright asphalt is in our own colours
STATES = ((-125.0, 24.4, -66.9, 49.4), (-160.6, 18.8, -154.7, 22.3))


def picture(w: World, cache: Path) -> np.ndarray | None:
    """The photo of a place as uint8 [row, column, rgb], first row in the north, or None where there is none."""
    x0, y0, x1, y1 = w.bbox
    if not any(a <= x0 and x1 <= c and b <= y0 and y1 <= d for a, b, c, d in STATES):
        return None
    store = cache / ("aerial_" + "_".join(f"{v:.5f}" for v in w.bbox) + ".jpg")
    if not store.is_file():
        step = max(PIXEL / 111_320.0, max(x1 - x0, y1 - y0) / 4000)
        ask = {"bbox": f"{x0},{y0},{x1},{y1}", "bboxSR": 4326, "imageSR": 4326, "size": f"{round((x1 - x0) / step)},{round((y1 - y0) / step)}",
               "format": "jpg", "compressionQuality": 90, "f": "image"}
        raw = overture._get(f"{SERVICE}?{urllib.parse.urlencode(ask)}")
        if raw[:2] != b"\xff\xd8":
            raise OSError("no picture: " + raw[:80].decode("latin-1"))
        store.write_bytes(raw)
    out = np.asarray(Image.open(io.BytesIO(store.read_bytes())).convert("RGB"))
    return out if out.max() > out.min() else None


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
    """Give buildings without a known roof colour the one in the photo. Returns how many got one."""
    try:
        img = picture(w, cache)
    except (OSError, ValueError) as error:                   # a nice extra, never a reason to fail
        print("no aerial photo:", error)
        return 0
    if img is None:
        return 0
    lanes = [shapely.LineString(r.line).buffer(max(r.width / 2 - 1.5, 1.0)) for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    _, road = _inside(w, img, lanes)
    if len(road) < 500:
        return 0
    lit = road[(road.sum(1) > np.percentile(road.sum(1), 30)) & (road[:, 1] < road[:, [0, 2]].max(1) + 12)]
    if len(lit) < 200:
        return 0
    grey = np.median(lit, axis=0)                            # streets are grey: takes haze and tint out of the photo
    cast = grey.mean() / grey * ROAD / np.clip(grey.mean(), 110, 150)       # concrete ones are brighter than asphalt
    todo = [b for b in w.buildings if not b.roof_color and not b.parent and b.poly.area > 15]
    at, rgb = _inside(w, img, [b.poly.buffer(-min(1.2, 0.12 * b.poly.area ** 0.5)) for b in todo])
    count = 0
    for i, c in enumerate(np.split(rgb, np.searchsorted(at, np.arange(1, len(todo))))):
        plant = c[:, 1] > np.maximum(c[:, 0], c[:, 2]) + 5
        c = c[~plant]
        if len(c) < 10 or plant.mean() > 0.6:                # below a tree
            continue
        c = c[c.sum(1) >= np.percentile(c.sum(1), 40)]       # the sunny side
        r, g, b = np.clip(np.median(c, axis=0) * cast, 0, 255).astype(int)
        todo[i].seen_from_above = True
        todo[i].roof_color = f"#{r:02x}{g:02x}{b:02x}"
        count += 1
    return count


def nearest(color, kind: str) -> str:
    """The roof material of a kind that looks most like a photographed colour. Hue counts more than light."""
    def far(rgb):
        a, b = np.array(rgb, float), np.array(color, float)
        tint = lambda v: np.array((v[0] - v[1], v[1] - v[2])) / max(v.mean(), 1.0) * 160
        return 0.35 * abs(a.mean() - b.mean() * 0.86) + float(np.abs(tint(a) - HAZE * tint(b)).sum())
    return min((k for k, v in ROOFS.items() if v[0] == kind), key=lambda k: far(ROOFS[k][1]))
