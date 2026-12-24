"""Tags of single OpenStreetMap ways, such as lane counts, which Overture leaves out but names the source way of.

The planet file on the public S3 bucket of OpenStreetMap holds its ways sorted by id in compressed blocks of about
1.5 MB. The index that comes with the app (`tools/index_planet.py`) tells which block holds a way, so a map needs a
few dozen blocks. Tags found once are kept in the cache folder.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import zlib
from pathlib import Path

import numpy as np

from .overture import _get

BUCKET = "https://osm-planet-us-west-2.s3.dualstack.us-west-2.amazonaws.com"
SHIPPED = Path(__file__).with_name("assets") / "index" / "planet.npz"
MARK = b"\x0a\x07OSMData"
# only these are kept: how a road is laid out and what stands along it
WANTED = re.compile(r"(lanes|turn|sidewalk|width|maxspeed|shoulder|parking|cycleway|busway|placement|change|divider)(:.*)?$"
                    r"|(highway|oneway|surface|lane_markings|lit|crossing|footway|junction|layer|name|access|service|dual_carriageway|kerb|smoothness)$")


# ---------------------------------------------------------------- protocol buffers

def _varint(b, i):
    shift = n = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 127) << shift
        if c < 128:
            return n, i
        shift += 7


def _fields(b, i=0, end=None):
    """(field number, value or (start, end), next position) of a message; stops at the end of incomplete data."""
    end = len(b) if end is None else end
    while i < end:
        try:
            tag, i = _varint(b, i)
            value, i = _varint(b, i)
        except IndexError:
            return
        if tag & 7 == 2:
            yield tag >> 3, (i, i + value)
            i += value
        else:
            yield tag >> 3, value


def _numbers(b, span):
    i, out = span[0], []
    while i < span[1]:
        n, i = _varint(b, i)
        out.append(n)
    return out


def header(d, p):
    """(start, length) of the block whose header begins at p."""
    end = p + 4 + int.from_bytes(d[p:p + 4], "big")
    return end, next(v for f, v in _fields(d, p + 4, end) if f == 3)


def packed(b):
    """(end, start) of the zlib data inside a block."""
    for f, v in _fields(b):
        if f == 3:
            return v[1], v[0]
    raise ValueError("The OpenStreetMap file is packed in an unknown way.")


def first_id(x):
    """(kind, id) of the first element of an unpacked block: kind 3 is ways, below are nodes, 4 relations."""
    for f, v in _fields(x):
        if f == 2 and v[0] + 40 < len(x):
            kind, inner = next(_fields(x, *v))
            return kind, next(_fields(x, *inner))[1] if kind == 3 else 0
    return None


def ways(x, wanted: set[int]) -> dict[int, dict[str, str]]:
    """Tags of the wanted ways of an unpacked block."""
    out, texts = {}, []
    for f, v in _fields(x):
        if f == 1:
            texts = [x[a:b] for g, (a, b) in _fields(x, *v)]
        elif f == 2:
            for kind, span in _fields(x, *v):
                if kind != 3:
                    continue
                parts = _fields(x, *span)
                number = next(parts)[1]
                if number in wanted:
                    parts = dict(parts)
                    keys, values = (_numbers(x, parts.get(n, (0, 0))) for n in (2, 3))
                    out[number] = {texts[k].decode(): texts[q].decode() for k, q in zip(keys, values)}
                    if len(out) == len(wanted):
                        return out
    return out


# ---------------------------------------------------------------- lookup

def newest() -> str:
    years = re.findall(r"<Prefix>planet/pbf/(\d+)/</Prefix>", _get(f"{BUCKET}/?list-type=2&prefix=planet/pbf/&delimiter=/").decode())
    xml = _get(f"{BUCKET}/?list-type=2&prefix=planet/pbf/{max(years)}/").decode()
    return max(re.findall(r"<Key>([^<]+\.osm\.pbf)</Key>", xml))


def way_tags(ids, cache: Path, progress=lambda *_: None) -> dict[int, dict[str, str]]:
    """{way id: its tags about the road}. Ways that no longer exist have no tags. Raises OSError without a network."""
    store = cache / "osm_ways.json"
    try:
        known = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    todo = np.array(sorted({int(i) for i in ids if str(i) not in known}), np.int64)
    if len(todo) and SHIPPED.is_file():
        with np.load(SHIPPED) as f:
            url, first, starts = f"{BUCKET}/{f['key']}", f["ids"], np.append(np.cumsum(f["starts"]), f["end"])
        block = np.searchsorted(first, todo, "right") - 1

        def read(k):
            mine = {int(i) for i in todo[block == k]}
            d = _get(url, (int(starts[k]), int(starts[k + 1]) - 1))
            body, length = header(d, 0)
            end, start = packed(d[body:body + length])
            return mine, ways(zlib.decompress(d[body + start:body + end]), mine)

        blocks = [int(k) for k in np.unique(block) if k >= 0]
        with cf.ThreadPoolExecutor(8) as pool:
            for n, (mine, got) in enumerate(pool.map(read, blocks)):
                progress("Downloading lane data", n / len(blocks))
                known.update({str(i): {k: v for k, v in got.get(i, {}).items() if WANTED.match(k)} for i in mine})
        cache.mkdir(parents=True, exist_ok=True)
        part = store.with_suffix(".part")
        part.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
        part.replace(store)
    return {int(i): known[str(int(i))] for i in ids if str(int(i)) in known}
