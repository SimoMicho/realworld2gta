"""Read a small bounding box from Overture Maps GeoParquet on S3.

Overture files are ~1 GB each. An index of all row groups (made from the file footers, ~1 GB of
them, so the index of one release comes with the app) tells which parts touch the bbox. Only those
are range-read into a sparse local copy that DuckDB can then query as a normal file.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import struct
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"
SHIPPED = Path(__file__).with_name("assets") / "index"
UA = {"User-Agent": "RealWorld2GTA/0.1"}
THEMES = {
    "segment": "transportation", "building": "buildings", "building_part": "buildings",
    "water": "base", "land_use": "base", "land": "base", "infrastructure": "base", "place": "places",
}


def _get(url: str, rng: tuple[int, int] | None = None, about: dict | None = None, tries: int = 4, wait: float = 60) -> bytes:
    """Download, or a part of it. `about` receives the response headers, names in lower case."""
    headers = dict(UA)
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=wait) as r:
                if about is not None:
                    about.update((k.lower(), v) for k, v in r.headers.items())
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
    raise AssertionError


def pick_release(cache: Path) -> str:
    """The release that comes with the app or was indexed before while Overture still offers it, else the newest."""
    xml = _get(f"{BUCKET}/?list-type=2&prefix=release/&delimiter=/").decode()
    offered = sorted(re.findall(r"<Prefix>release/([^<]+)/</Prefix>", xml))
    ready = [r for r in offered if any((d / r / "building.parquet").is_file() for d in (SHIPPED, cache / "index"))]
    return (ready or offered)[-1]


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


def _sparse(path: Path, blocks: list[tuple[int, bytes]]) -> None:
    """Write a file that only takes up the room of its blocks. No truncate(): on Windows that writes zeros."""
    with open(path, "wb") as f:
        if sys.platform == "win32":                          # Windows fills the gaps unless told not to
            import ctypes
            import msvcrt
            done = ctypes.c_ulong()
            if not ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl(
                    ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno())), 0x900C4, None, 0, None, 0, ctypes.byref(done), None):  # FSCTL_SET_SPARSE
                raise OSError("The map data folder has to be on an NTFS drive.")
        for off, data in blocks:
            f.seek(off)
            f.write(data)


def _footer(key: str, size: int, store: str = BUCKET) -> bytes:
    """The end of a parquet file, which describes the rest."""
    guess = min(size, 1 << 20)
    tail = _get(f"{store}/{key}", (size - guess, size - 1))
    need = struct.unpack("<I", tail[-8:-4])[0] + 8
    return tail[-need:] if need <= guess else _get(f"{store}/{key}", (size - need, size - 1))


def _sql(path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def index(kind: str, release: str, cache: Path) -> Path:
    """Table of all row groups of a type: file, its size and footer size, byte range, bounds in degrees."""
    out = Path("index") / release / f"{kind}.parquet"
    for path in (SHIPPED.parent / out, cache / out):
        if path.is_file():
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    files = _list(release, kind)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        def save(i):
            tail = _footer(*files[i])
            (Path(tmp) / f"{i}.parquet").write_bytes(b"PAR1" + tail)
            return i, *files[i], len(tail)
        with cf.ThreadPoolExecutor(16) as pool:
            rows = list(pool.map(save, range(len(files))))
        con = duckdb.connect()
        con.execute("CREATE TABLE files (i INT, key VARCHAR, size BIGINT, tail BIGINT)")
        con.executemany("INSERT INTO files VALUES (?, ?, ?, ?)", rows)
        side = lambda name, stat: f"max(TRY_CAST({stat} AS DOUBLE)) FILTER (WHERE path_in_schema = 'bbox, {name}')"
        con.execute(f"""COPY (
            SELECT key, size, tail, a, b, xmin, ymin, xmax, ymax FROM (
                SELECT CAST(regexp_extract(file_name, '([0-9]+)\\.parquet$', 1) AS INT) AS i,
                       min(least(coalesce(nullif(dictionary_page_offset, 0), data_page_offset), data_page_offset)) AS a,
                       max(least(coalesce(nullif(dictionary_page_offset, 0), data_page_offset), data_page_offset) + total_compressed_size) AS b,
                       {side('xmin', 'stats_min_value')} AS xmin, {side('ymin', 'stats_min_value')} AS ymin,
                       {side('xmax', 'stats_max_value')} AS xmax, {side('ymax', 'stats_max_value')} AS ymax
                FROM parquet_metadata({_sql(Path(tmp) / '*.parquet')}) GROUP BY file_name, row_group_id
            ) JOIN files USING (i) ORDER BY key, a) TO {_sql(Path(tmp) / 'index')} (FORMAT parquet, COMPRESSION zstd)""")
        con.close()                                          # Windows cannot delete open files
        os.replace(Path(tmp) / "index", path)
    return path


def fetch(kind: str, bbox: tuple[float, float, float, float], cache: Path, release: str) -> list[dict]:
    """Return raw rows (geometry as WKB bytes) of one Overture type inside bbox (w, s, e, n)."""
    w, s, e, n = bbox
    tag = "_".join(f"{v:.5f}" for v in bbox)
    cache.mkdir(parents=True, exist_ok=True)
    result = cache / f"{kind}_{release}_{tag}.parquet"
    con = duckdb.connect()
    if not result.exists():
        hits = con.execute(f"""SELECT key, size, tail, a, b FROM read_parquet({_sql(index(kind, release, cache))})
                               WHERE xmin <= ? AND xmax >= ? AND ymin <= ? AND ymax >= ?""", [e, w, n, s]).fetchall()
        if not hits:
            return []

        def pull(h):
            key, _, _, a, b = h
            step = 8 << 20
            return [(o, _get(f"{BUCKET}/{key}", (o, min(o + step, b) - 1))) for o in range(a, b, step)]
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            blocks: dict[str, list] = {}
            with cf.ThreadPoolExecutor(6) as pool:
                for (key, size, tail, *_), got in zip(hits, pool.map(pull, hits)):
                    if key not in blocks:
                        blocks[key] = [(0, b"PAR1"), (size - tail, _get(f"{BUCKET}/{key}", (size - tail, size - 1)))]
                    blocks[key].extend(got)
            for i, parts in enumerate(blocks.values()):
                _sparse(Path(tmp) / f"{i}.parquet", parts)
            files = "[" + ",".join(_sql(Path(tmp) / f"{i}.parquet") for i in range(len(blocks))) + "]"
            con.execute(
                f"""COPY (SELECT * FROM read_parquet({files}) WHERE bbox.xmin<={e} AND bbox.xmax>={w}
                    AND bbox.ymin<={n} AND bbox.ymax>={s}) TO {_sql(Path(tmp) / "result")} (FORMAT parquet)""")
            con.close()
            os.replace(Path(tmp) / "result", result)
        con = duckdb.connect()
    cur = con.execute("SELECT * FROM read_parquet(?)", [str(result)])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]
