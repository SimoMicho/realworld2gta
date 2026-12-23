"""Read a small bounding box from Overture Maps GeoParquet on S3.

Overture files are ~1 GB each. Instead of downloading them we fetch each file's
footer, ask DuckDB which row groups touch the bbox, and range-read only those
into a sparse local copy that DuckDB can then query as a normal file.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import struct
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"
UA = {"User-Agent": "RealWorld2GTA/0.1"}
THEMES = {
    "segment": "transportation", "building": "buildings", "building_part": "buildings",
    "water": "base", "land_use": "base", "land": "base", "infrastructure": "base",
}


def _get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    headers = dict(UA)
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


def latest_release() -> str:
    xml = _get(f"{BUCKET}/?list-type=2&prefix=release/&delimiter=/").decode()
    return sorted(re.findall(r"<Prefix>release/([^<]+)/</Prefix>", xml))[-1]


def _list(release: str, kind: str) -> list[tuple[str, int]]:
    prefix = f"release/{release}/theme={THEMES[kind]}/type={kind}/"
    out, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        xml = _get(url).decode()
        out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", xml)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            return out
        token = m.group(1)


def _sparse(path: Path, size: int, blocks: list[tuple[int, bytes]]) -> None:
    with open(path, "r+b" if path.exists() else "wb") as f:
        f.truncate(size)
        for off, data in blocks:
            f.seek(off)
            f.write(data)


def _footer(key: str, size: int, local: Path) -> None:
    if local.exists():
        return
    guess = min(size, 1 << 20)
    tail = _get(f"{BUCKET}/{key}", (size - guess, size - 1))
    need = struct.unpack("<I", tail[-8:-4])[0] + 8
    if need > guess:
        tail = _get(f"{BUCKET}/{key}", (size - need, size - 1))
    tmp = local.with_suffix(".tmp")
    _sparse(tmp, size, [(0, b"PAR1"), (size - len(tail), tail)])
    tmp.replace(local)


def fetch(kind: str, bbox: tuple[float, float, float, float], cache: Path, release: str) -> list[dict]:
    """Return raw rows (geometry as WKB bytes) of one Overture type inside bbox (w, s, e, n)."""
    w, s, e, n = bbox
    tag = "_".join(f"{v:.5f}" for v in bbox)
    result = cache / f"{kind}_{release}_{tag}.parquet"
    con = duckdb.connect()
    if not result.exists():
        fdir = cache / "footers" / release / kind
        fdir.mkdir(parents=True, exist_ok=True)
        files = [(k, size, fdir / Path(k).name) for k, size in _list(release, kind)]
        with cf.ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda t: _footer(*t), files))
        hits = []
        for key, size, local in files:
            rows = con.execute(
                """SELECT row_group_id, path_in_schema, stats_min_value, stats_max_value,
                          coalesce(dictionary_page_offset, data_page_offset), data_page_offset,
                          total_compressed_size
                   FROM parquet_metadata(?)""", [str(local)]).fetchall()
            groups: dict[int, dict] = {}
            for rg, col, lo, hi, doff, off, length in rows:
                g = groups.setdefault(rg, {"st": {}, "a": 1 << 62, "b": 0})
                start = min(o for o in (doff, off) if o)
                g["a"], g["b"] = min(g["a"], start), max(g["b"], start + length)
                if col.replace(" ", "").startswith("bbox,"):
                    g["st"][col.replace(" ", "")[5:]] = (float(lo), float(hi))
            for g in groups.values():
                st = g["st"]
                if (st["xmin"][0] <= e and st["xmax"][1] >= w and st["ymin"][0] <= n and st["ymax"][1] >= s):
                    hits.append((key, local, g["a"], g["b"]))
        def pull(h):
            key, local, a, b = h
            step = 8 << 20
            return local, [(o, _get(f"{BUCKET}/{key}", (o, min(o + step, b) - 1))) for o in range(a, b, step)]
        touched = set()
        with cf.ThreadPoolExecutor(6) as pool:
            for local, blocks in pool.map(pull, hits):
                _sparse(local, local.stat().st_size, blocks)
                touched.add(str(local))
        if not touched:
            return []
        lst = "[" + ",".join("'" + t.replace("'", "''") + "'" for t in sorted(touched)) + "]"
        con.execute(
            f"""COPY (SELECT * FROM read_parquet({lst}) WHERE bbox.xmin<={e} AND bbox.xmax>={w}
                AND bbox.ymin<={n} AND bbox.ymax>={s}) TO '{str(result).replace("'", "''")}' (FORMAT parquet)""")
        for t in touched:  # drop heavy blocks; footers are refetched if needed
            Path(t).unlink()
    cur = con.execute("SELECT * FROM read_parquet(?)", [str(result)])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]
