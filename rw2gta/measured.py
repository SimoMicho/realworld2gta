"""Measured building heights for the parts of the world where the map has none.

GlobalBuildingAtlas estimates the height of 2.7 billion buildings from satellite pictures (Zhu et al. 2025). Its copy on
Source Cooperative has one parquet file for every 5 x 5 degrees, sorted by place, so a small area needs a few hundred kilobytes.

It draws everything towards the middle: Paris and Istanbul come out a third too low, a street of two storeys in Tokyo or Delhi half as high
as it is. So `openbuildings` comes first where it exists, and elsewhere the atlas is corrected (`corrected`), by the buildings of the same
map whose height somebody mapped as far as there are any.
"""
from __future__ import annotations

import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import shapely

from . import openbuildings, overture, streets, styles
from .world import DEFAULT_FLOORS, World

STORE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop"
FOLDER = "tge-labs/globalbuildingatlas-lod1/"
STOREY = {"house": 2.9, "apartments": 3.0, "commercial": 3.8, "office": 3.7, "industrial": 5.0, "civic": 3.8}
TWO_STOREYS = {"JP", "KR", "TW"}                            # hardly a house in town has one floor, yet the atlas says 3.4 m for Tokyo


def _names(bbox):
    lon = lambda v: f"{'e' if v >= 0 else 'w'}{abs(v):03d}"
    lat = lambda v: f"{'n' if v >= 0 else 's'}{abs(v):02d}"
    for x in range(math.floor(bbox[0] / 5) * 5, math.floor(bbox[2] / 5) * 5 + 1, 5):
        for y in range(math.floor(bbox[1] / 5) * 5, math.floor(bbox[3] / 5) * 5 + 1, 5):
            yield f"{FOLDER}{lon(x)}_{lat(y + 5)}_{lon(x + 5)}_{lat(y)}.parquet"


def fetch(bbox, cache: Path) -> np.ndarray:
    """(longitude, latitude, height) of all measured buildings in the box."""
    store = cache / ("heights_" + "_".join(f"{v:.5f}" for v in bbox) + ".npy")
    if store.is_file():
        return np.load(store)
    rows, (w, s, e, n) = [], bbox
    for key in _names(bbox):
        listing = overture._get(f"{STORE}/?list-type=2&prefix={key}").decode()
        size = re.search(r"<Size>(\d+)</Size>", listing)
        if not size:
            continue                                         # open sea
        size = int(size.group(1))
        tail = overture._footer(key, size, STORE)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path, con = Path(tmp) / "part.parquet", duckdb.connect()
            overture._sparse(path, [(0, b"PAR1"), (size - len(tail), tail)])
            side = lambda name, stat: f"max(TRY_CAST({stat} AS DOUBLE)) FILTER (WHERE path_in_schema = 'bbox, {name}')"
            first = "min(least(coalesce(nullif(dictionary_page_offset, 0), data_page_offset), data_page_offset))"
            groups = con.execute(f"""SELECT * FROM (
                SELECT {first} FILTER (WHERE path_in_schema = 'height') AS a, {first} FILTER (WHERE path_in_schema = 'geometry') AS b,
                       {side('xmin', 'stats_min_value')} AS x0, {side('ymin', 'stats_min_value')} AS y0,
                       {side('xmax', 'stats_max_value')} AS x1, {side('ymax', 'stats_max_value')} AS y1
                FROM parquet_metadata({overture._sql(path)}) GROUP BY row_group_id)
                WHERE x0 <= {e} AND x1 >= {w} AND y0 <= {n} AND y1 >= {s}""").fetchall()
            if groups:
                overture._sparse(path, [(0, b"PAR1"), (size - len(tail), tail)] + [(a, overture._get(f"{STORE}/{key}", (a, b - 1))) for a, b, *_ in groups])
                rows += con.execute(f"""SELECT (bbox.xmin + bbox.xmax) / 2, (bbox.ymin + bbox.ymax) / 2, height FROM read_parquet({overture._sql(path)})
                    WHERE height > 0 AND bbox.xmin <= {e} AND bbox.xmax >= {w} AND bbox.ymin <= {n} AND bbox.ymax >= {s}""").fetchall()
            con.close()
    out = np.array(rows, float).reshape(-1, 3)
    np.save(store, out)
    return out


def _defaults(w: World) -> list:
    """Buildings whose mapped height is only a filler: some imports write one low value for every building they know nothing about
    (3.8 m for half of Ipanema)."""
    known = [b for b in w.buildings if b.height_known and not b.parent and b.scan is None]
    same = Counter(round(b.height, 2) for b in known if b.height < 4.5 and abs(b.height / 3.3 - round(b.height / 3.3)) > 0.01)     # not from floors
    fillers = {h for h, n in same.items() if n >= 20 and n > 0.2 * len(known)}
    return [b for b in known if round(b.height, 2) in fillers]


def corrected(height, pairs=()):
    """What a height of the atlas means. `pairs` are (true, atlas) heights of buildings on the same map.

    The curve comes from 3,000 mapped buildings in twenty cities; fifteen buildings of the place itself weigh as much as the curve."""
    height = np.asarray(height, float)
    curve = height * np.interp(height, [3, 14, 19], [1.25, 1.2, 1.0])
    if not len(pairs):
        return curve
    true, atlas = np.asarray(pairs, float).T
    local = np.median(np.log(true / corrected(atlas)))
    return curve * np.exp(np.clip(local, -0.5, 0.7) * len(true) / (len(true) + 15))


def _seen(b, heights) -> float:
    """Height of a building in the picture. Blurred edges make low houses too low, so there the higher parts of the footprint count; a
    tower is wide enough for the median, and what is higher there comes from the towers next to it."""
    x0, y0, x1, y1 = b.poly.bounds
    step = max(1.0, math.sqrt((x1 - x0) * (y1 - y0) / 2500))
    x, y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    inside = shapely.contains_xy(b.poly, x, y)
    if not inside.any():
        return 0.0
    middle, high = np.percentile(heights(x[inside], y[inside]), (50, 80))
    return float(high + (middle - high) * np.interp(high, (10, 20), (0, 1)))


def _set(b, height, attic):
    """`attic` is what a sloping roof adds to the storeys of a house."""
    b.height, b.floors = height, max(1, round((height - (attic if b.kind == "house" else 0)) / STOREY.get(b.kind, 3.3)))


def fill(w: World, cache: Path) -> int:
    """Give buildings without a (believable) known height the measured one. Returns how many got one."""
    streets.small_homes(w)                                   # first, or homes the size of a shed would be left out
    fillers = _defaults(w)
    doubted = {id(b) for b in fillers}
    todo = [b for b in w.buildings if (not b.height_known or id(b) in doubted) and not b.parent and b.min_height == 0 and b.kind != "shed"]
    if not todo:
        return 0
    count, rest = 0, []
    attic = 0.0 if styles.rules_of(styles.region(w.lat0, w.lon0, w))["house"]["roof"].startswith("flat") else 1.7
    try:
        heights = openbuildings.load(w, cache)
    except (OSError, ValueError) as error:                   # a nice extra, never a reason to fail
        print("no heights from Open Buildings:", error)
        heights = None
    for b in todo:
        height = _seen(b, heights) if heights else 0.0
        if height < 2.0:                                     # not in the picture: too new, or too small to be seen
            rest.append(b)
        elif id(b) not in doubted or height > 1.6 * b.height:
            _set(b, max(height, 3.0), attic)
            b.height_known = True
            count += 1
    if not rest:
        return count
    try:
        found = fetch(w.bbox, cache)
    except (OSError, duckdb.Error) as error:
        print("no measured heights:", error)
        return count
    if not len(found):
        return count
    xy = np.column_stack(((found[:, 0] - w.lon0) * w.kx, (found[:, 1] - w.lat0) * 111_320.0))
    tree = shapely.STRtree(shapely.points(xy))

    def atlas(b):
        hit = tree.query(b.poly, predicate="intersects")
        return float(np.median(found[hit, 2])) if len(hit) else 0.0
    pairs = [(b.height, h) for b in w.buildings if b.height_known and id(b) not in doubted and not b.parent and b.poly.area > 35 and (h := atlas(b)) > 0]
    for b in rest:
        height = atlas(b)
        if not height:
            continue
        height = float(np.clip(corrected(height, pairs), 3.0, 300.0))
        if id(b) in doubted and height < 2.2 * b.height:
            continue
        if b.poly.area < 150:                                # satellites blur small buildings into their surroundings
            height = min(height, 2.2 * DEFAULT_FLOORS[b.kind] * 3.3)
        if b.kind == "house" and w.country in TWO_STOREYS and b.poly.area > 35:
            height = max(height, 6.0)
        _set(b, height, attic)
        count += 1
    return count
