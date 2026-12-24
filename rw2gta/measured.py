"""Measured building heights for the parts of the world where the map has none.

GlobalBuildingAtlas estimates the height of 2.7 billion buildings from satellite pictures (Zhu et al. 2025). Its copy on
Source Cooperative has one parquet file for every 5 x 5 degrees, sorted by place, so a small area needs a few hundred kilobytes.
"""
from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import shapely

from . import overture
from .world import DEFAULT_FLOORS, World

STORE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop"
FOLDER = "tge-labs/globalbuildingatlas-lod1/"
STOREY = {"house": 2.9, "apartments": 3.0, "commercial": 3.8, "office": 3.7, "industrial": 5.0, "civic": 3.8}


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


def fill(w: World, cache: Path) -> int:
    """Give buildings without a known height the measured one. Returns how many got one."""
    todo = [b for b in w.buildings if not b.height_known and not b.parent and b.min_height == 0]
    if len(todo) < 1:
        return 0
    try:
        found = fetch(w.bbox, cache)
    except (OSError, duckdb.Error) as error:                 # a nice extra, never a reason to fail
        print("no measured heights:", error)
        return 0
    if not len(found):
        return 0
    xy = np.column_stack(((found[:, 0] - w.lon0) * w.kx, (found[:, 1] - w.lat0) * 111_320.0))
    tree, count = shapely.STRtree(shapely.points(xy)), 0
    for b in todo:
        hit = tree.query(b.poly, predicate="intersects")
        if not len(hit):
            continue
        height = float(np.median(found[hit, 2]))
        if b.kind == "shed":
            continue
        usual = DEFAULT_FLOORS[b.kind] * 3.3
        height = float(np.clip(height, 3.0, 300.0))
        if b.poly.area < 150:                                # satellites blur small buildings into their surroundings
            height = min(height, 2.2 * usual)
        b.height, b.floors = height, max(1, round(height / STOREY.get(b.kind, 3.3)))
        count += 1
    return count
