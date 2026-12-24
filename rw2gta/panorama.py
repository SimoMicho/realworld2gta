"""Real wall colours from free street photos.

Panoramax is an open collection of street photos that anybody may use without a key. Its round photos say where they were taken and
which way they look, so every wall facing one can be found in it. As with roofs, a photo is only measured and never put on
the map: a wall gets the closest of the materials that belong to its region.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import math
import urllib.parse
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from . import overture
from .facades import WALLS
from .world import World

SEARCH = "https://api.panoramax.xyz/api/search"
CREDIT = "Street photos measured for wall colours: Panoramax contributors (CC BY-SA 4.0, Licence Ouverte 2.0)"
CELL = 160.0                                                 # metres searched at once, the service returns 100 at most
MOST = 160                                                   # photos for one map
REACH = 26.0                                                 # metres from a photo to a wall
EYE = 2.2                                                    # height of the camera
LOOKS = 2                                                    # photos wanted per wall


def _search(w: World) -> list[dict]:
    """Round photos on the map: where, which way, and the address of the small version."""
    nx, ny = (max(1, math.ceil(2 * v / CELL)) for v in (w.half_w, w.half_h))
    x0, y0, x1, y1 = w.bbox
    boxes = [(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny, x0 + (x1 - x0) * (i + 1) / nx, y0 + (y1 - y0) * (j + 1) / ny)
             for i in range(nx) for j in range(ny)]
    ask = lambda b: json.loads(overture._get(SEARCH + "?" + urllib.parse.urlencode({"limit": 100, "bbox": ",".join(f"{v:.6f}" for v in b)})))
    if not ask(w.bbox).get("features"):                      # nobody has been here: one question is enough
        return []
    out = {}
    with cf.ThreadPoolExecutor(6) as pool:
        for got in pool.map(ask, boxes):
            for f in got.get("features", ()):
                p = f["properties"]
                turn, lens = p.get("view:azimuth"), p.get("pers:interior_orientation") or {}
                if turn is None or lens.get("field_of_view") != 360 or "sd" not in f.get("assets", {}):
                    continue
                at = w.project(shapely.Point(f["geometry"]["coordinates"][:2]))
                out[f["id"]] = {"x": at.x, "y": at.y, "turn": math.radians(turn), "pitch": math.radians(p.get("pers:pitch") or 0.0),
                                "roll": math.radians(p.get("pers:roll") or 0.0), "url": f["assets"]["sd"]["href"]}
    return list(out.values())


def _fronts(w: World):
    """The outside walls that a street photo could show: (building, middle, direction along, normal, length)."""
    out = []
    for i, b in enumerate(w.buildings):
        if b.parent or b.facade_color or b.min_height > 2 or b.height < 3 or b.poly.area < 25:
            continue
        ring = np.asarray(shapely.geometry.polygon.orient(b.poly).exterior.simplify(0.4).coords)
        for p, q in zip(ring[:-1], ring[1:]):
            long = float(np.hypot(*(q - p)))
            if long >= 4:
                along = (q - p) / long
                out.append((i, (p + q) / 2, along, np.array((along[1], -along[0])), long))
    return out


def _choose(w: World, photos, fronts):
    """{photo: [fronts it shows]}: few photos that together show many walls."""
    tree = shapely.STRtree([b.poly for b in w.buildings])
    mid = shapely.points([f[1] + 0.4 * f[3] for f in fronts])
    near = shapely.STRtree(mid)
    sees = []
    for n, p in enumerate(photos):
        at = shapely.Point(p["x"], p["y"])
        if len(tree.query(at, "within")):
            continue
        mine = []
        for k in near.query(at, "dwithin", REACH):
            to = np.array((p["x"], p["y"])) - fronts[k][1]
            far = float(np.hypot(*to))
            if far > 4 and to @ fronts[k][3] / far > 0.5 and not len(tree.query(shapely.LineString([at, mid[k]]), "intersects")):
                mine.append(int(k))
        sees.append((n, mine))
    left = np.full(len(fronts), LOOKS)
    chosen = {}
    while sees and len(chosen) < MOST:
        n, mine = max(sees, key=lambda s: sum(left[s[1]]))
        if sum(left[mine]) < 1:
            break
        chosen[n] = mine
        left[mine] = np.maximum(left[mine] - 1, 0)
        sees = [s for s in sees if s[0] != n]
    return chosen


def _pixels(photo, shape, points):
    """Row and column in the round photo of points relative to the camera (east, north, up)."""
    e, n, u = points.T
    s, c = math.sin(photo["turn"]), math.cos(photo["turn"])
    ahead, right = e * s + n * c, e * c - n * s
    s, c = math.sin(photo["pitch"]), math.cos(photo["pitch"])
    ahead, up = ahead * c + u * s, u * c - ahead * s
    s, c = math.sin(photo["roll"]), math.cos(photo["roll"])
    right, up = right * c - up * s, up * c + right * s
    h, wide = shape[:2]
    col = (np.arctan2(right, ahead) / (2 * math.pi) + 0.5) * wide
    row = (0.5 - np.arctan2(up, np.hypot(ahead, right)) / math.pi) * h
    return np.clip(row, 0, h - 1).astype(int), col.astype(int) % wide


def _samples(w: World, photo, front):
    """Points on the upper floors of a wall, seen from the camera: the ground floor hides behind cars and shop signs."""
    i, mid, along, _, long = front
    top = w.buildings[i].height
    low = 3.8 if top > 7 else 1.6
    side = np.linspace(-0.32, 0.32, 24) * min(long, 16)
    up = np.linspace(low, max(low + 0.8, min(top * 0.85, 16)), 24)
    s, u = (v.ravel() for v in np.meshgrid(side, up))
    flat = mid + s[:, None] * along - np.array((photo["x"], photo["y"]))
    return np.column_stack([flat, u - EYE])


def _wall_colour(c: np.ndarray):
    """The colour of the wall itself among the pixels of a front, or None where something else is in the way."""
    r, g, b = c.T
    light = c.mean(1)
    other = (b > r + 22) | (g > np.maximum(r, b) + 6) | (light > 247) | (light < 28)       # sky and glass, trees, glare, holes
    c, light = c[~other], light[~other]
    if len(c) < 0.45 * len(r):
        return None
    keep = (light >= np.percentile(light, 40)) & (light <= np.percentile(light, 85))      # between dark windows and white frames
    return np.median(c[keep], axis=0)


def measure(w: World, photo, img: np.ndarray, fronts):
    """{building: [colours]} from one photo."""
    a, d = (v.ravel() for v in np.meshgrid(np.linspace(0, 2 * math.pi, 90), np.linspace(3.5, 8, 6)))
    street = img[_pixels(photo, img.shape, np.column_stack([d * np.sin(a), d * np.cos(a), np.full(len(a), -EYE)]))].astype(float)
    grey = np.median(street, axis=0)
    cast = np.clip(grey.mean() / np.maximum(grey, 1), 0.95, 1.06)                          # asphalt is grey, more or less
    seen = {}
    for f in fronts:
        c = _wall_colour(img[_pixels(photo, img.shape, _samples(w, photo, f))].astype(float) * cast)
        if c is not None:
            seen.setdefault(f[0], []).append(c)
    if seen:                                                  # what lies in the shade is not dark paint
        bright = np.median([v.mean() for x in seen.values() for v in x])
        seen = {k: [v * np.clip(165 / bright, 0.8, 1.7) for v in x] for k, x in seen.items()}
    return seen


def fill(w: World, cache: Path) -> int:
    """Give buildings the wall colour that street photos show. Returns how many got one."""
    store = cache / ("street_" + "_".join(f"{v:.5f}" for v in w.bbox) + ".json")
    if store.is_file():
        seen = json.loads(store.read_text())
    else:
        try:
            photos = _search(w)
        except (OSError, ValueError) as error:               # a nice extra, never a reason to fail
            print("no street photos:", error)
            return 0
        fronts = _fronts(w)
        chosen = _choose(w, photos, fronts) if photos and fronts else {}

        missed = []

        def look(n):
            if len(missed) > 8:                              # that server is out of reach: do not knock at the door for minutes
                return None
            try:
                img = np.asarray(Image.open(io.BytesIO(overture._get(photos[n]["url"]))).convert("RGB"))
            except (OSError, ValueError):
                missed.append(n)
                return None
            missed.clear()
            return measure(w, photos[n], img, [fronts[k] for k in chosen[n]])

        found, lost = {}, 0
        with cf.ThreadPoolExecutor(8) as pool:
            for got in pool.map(look, chosen):
                lost += got is None
                for i, c in (got or {}).items():
                    found.setdefault(i, []).extend(c)
        seen = {}
        for i, c in found.items():
            p = w.buildings[i].poly.representative_point()
            seen[f"{p.x:.1f},{p.y:.1f}"] = [int(v) for v in np.clip(np.median(c, axis=0), 0, 255)]
        if chosen and lost > len(chosen) / 2:
            print(f"street photos: {lost} of {len(chosen)} did not arrive")
        else:
            store.write_text(json.dumps(seen))
    count = 0
    for b in w.buildings:
        p = b.poly.representative_point()
        c = seen.get(f"{p.x:.1f},{p.y:.1f}")
        if c:
            b.wall_seen = tuple(c)
            count += 1
    if count:
        w.credits.append(CREDIT)
    return count


def nearest(color, options) -> str:
    """The wall material, among those of the region, that looks most like a photographed colour."""
    kinds = {WALLS[k][0] for k in options} - {"curtain", "panes"}
    if not kinds:
        return options[0]
    more = [k for k, v in WALLS.items() if v[0] in kinds and v[0] in ("brick", "stucco", "siding")]        # these come in any colour
    b = np.array(color, float)
    if 0 <= b[2] - b[0] < 0.2 * b.mean():                    # shade is lit by the sky: that is not blue paint
        b[:] = b.mean()
    tint = lambda v: np.array((v[0] - v[1], v[1] - v[2])) / max(v.mean(), 1.0) * 160

    def far(k):
        a = np.array(WALLS[k][1], float)
        return 0.4 * abs(a.mean() - b.mean()) + float(np.abs(tint(a) - 1.25 * tint(b)).sum()) + (0 if k in options else 22)
    return min({*options, *more} - {k for k, v in WALLS.items() if v[0] in ("curtain", "panes")}, key=far)
