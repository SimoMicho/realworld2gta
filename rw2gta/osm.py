"""Tags of single OpenStreetMap ways, such as lane counts, which Overture leaves out but names the source way of.

The planet file on the public S3 bucket of OpenStreetMap holds its ways sorted by id in compressed blocks of about
1.5 MB. The index that comes with the app (`tools/index_planet.py`) tells which block holds a way, so a map needs a
few dozen blocks. Tags found once are kept in the cache folder.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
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
                    r"|(destination)(:.*)?$|(junction:ref|ref|int_ref|highway|oneway|surface|lane_markings|lit|crossing|footway|junction|layer|name|access|service|dual_carriageway|kerb|smoothness)$")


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
    store = cache / "osm_ways2.json"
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


# ---------------------------------------------------------------- signs mapped one by one

CELL = 5000                                                  # width of a map cell of the file in hundred-thousandths of a degree
SIGNS = SHIPPED.with_name("signs.npz")                       # written by tools/index_signs.py
# number of a sign in its country's catalogue; a speed sign carries its limit in brackets or behind a dash
CODES = {
    "speed": "DE:274 FR:B14 GB:670 US:R2-1 ES:R301 NL:A1 PL:B-33 CZ:B20a BE:C43 IT:II.50 FI:361 PT:C13 NO:362 CH:2.30 SE:C31",
    "stop": "DE:206 FR:AB4 GB:601.1 US:R1-1 CA:R1-1 ES:R2 NL:B7 PL:B-20 CZ:P6 BE:B5 FI:232 PT:B2 NO:204 CH:3.01 SE:B2 IT:II.37",
    "give_way": "DE:205 FR:AB3a GB:602 US:R1-2 ES:R1 NL:B6 PL:A-7 CZ:P4 BE:B1 FI:231 PT:B1 NO:202 CH:3.02 SE:B1 IT:II.36",
    "no_entry": "DE:267 FR:B1 GB:616 US:R5-1 ES:R101 NL:C2 PL:B-2 CZ:B2 BE:C1 FI:331 PT:C1 NO:302 CH:2.02 SE:C1 IT:II.47",
    "one_way": "DE:220 FR:C12 GB:652 ES:S11 NL:C3 PL:D-3 CZ:IP4b BE:F19",
    "walk": "DE:350 FR:C20a US:W11-2 ES:S13 NL:L2 PL:D-6 CZ:IP6 BE:F49 FI:511 CH:4.11 SE:B3",
    "priority": "DE:306 FR:AB6 ES:R3 NL:B1 PL:D-1 CZ:P2 BE:B9",
    "closed": "DE:250 FR:B0 ES:R100 NL:C1 PL:B-1 CZ:B1 BE:C3 IT:II.46",
    "no_stopping": "DE:283 FR:B6d ES:R307 NL:E2 PL:B-36 CZ:B28 BE:E3 FI:371",
    "no_parking": "DE:286 FR:B6a1 ES:R308 NL:E1 PL:B-35 CZ:B29 BE:E1 FI:372",
    "parking": "DE:314 FR:C1a GB:801 ES:S17 NL:E4 PL:D-18 CZ:IP11a BE:E9a FI:521",
}
KNOWN = {code.lower(): kind for kind, codes in CODES.items() for code in codes.split()}
WORDS = {"maxspeed": "speed", "stop": "stop", "give_way": "give_way", "yield": "give_way", "no_entry": "no_entry", "oneway": "one_way",
         "pedestrian_crossing": "walk", "crosswalk": "walk", "priority_road": "priority", "no_parking": "no_parking", "no_stopping": "no_stopping"}
POINTS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()


def sign_kind(tags: dict[str, str]) -> str | None:
    """What a mapped sign shows, such as "stop" or "speed:30 mph"; None for signs we do not make."""
    if "shows" in tags:
        return tags["shows"]
    country = ""
    for part in re.split(r"[;,|]", tags.get("traffic_sign", "")):
        m = re.match(r"\s*(?:([A-Z]{2}):)?\s*([^\[\s]+)\s*(?:\[([^\]]*)\])?", part)
        if not m:
            continue
        country = m[1] or country
        code, value = re.sub(r"^([a-z])0", r"\1", m[2].lower()), m[3]
        kind = WORDS.get(code) or KNOWN.get(f"{country}:{code}".lower())
        if kind is None and code.startswith("362."):
            kind, value = KNOWN.get(f"{country}:362".lower()), value or code[4:]
        if kind is None and "-" in code:                     # the limit or the variant follows the number: DE:274-30
            stem, _, tail = code.rpartition("-")
            kind, value = KNOWN.get(f"{country}:{stem}".lower()), value or tail
            if kind != "speed" and stem not in ("205", "206", "220", "267", "283", "286", "314", "350"):
                kind = None
        if kind == "speed":
            n = re.match(r"(\d{1,3})(?!\d)\s*(mph)?", tags.get("maxspeed") or value or "")
            if not n or not 5 <= int(n[1]) <= 140:
                continue
            return f"speed:{int(n[1])} {'mph' if n[2] or country in ('US', 'GB') else 'km/h'}"
        if kind:
            return kind
    return None


def facing(tags: dict[str, str]) -> float | None:
    """Compass bearing in degrees towards which the picture of a sign looks."""
    v = (tags.get("traffic_sign:direction") or tags.get("direction") or "").strip()
    if v.upper() in POINTS:
        return POINTS.index(v.upper()) * 22.5
    try:
        v = float(v)
    except ValueError:
        return None
    return v % 360 if math.isfinite(v) else None


def signs(bbox) -> list[tuple[float, float, dict[str, str]]]:
    """(longitude, latitude, tags) of the signs mapped one by one in (west, south, east, north), from the file that comes with
    the app. `shows` is their `sign_kind`, `direction` a bearing, "forward", "backward" or missing."""
    if not SIGNS.is_file():
        return []
    west, south, east, north = (round(v * 1e5) for v in bbox)
    west, south, east, north = west + 18000000, south + 9000000, east + 18000000, north + 9000000
    out = []
    with np.load(SIGNS) as f:
        cells, ends = np.cumsum(f["cells"], dtype=np.int64), np.cumsum(f["counts"], dtype=np.int64)
        x, y, kind, look, kinds = (f[k] for k in ("x", "y", "kind", "look", "kinds"))
    for row in range(south // CELL, north // CELL + 1):
        for column in range(west // CELL, east // CELL + 1):
            k = np.searchsorted(cells, row * 40000 + column)
            if k == len(cells) or cells[k] != row * 40000 + column:
                continue
            for i in range(ends[k - 1] if k else 0, ends[k]):
                a, b = column * CELL + int(x[i]), row * CELL + int(y[i])
                if west <= a <= east and south <= b <= north:
                    tags = {"shows": str(kinds[kind[i]])}
                    if look[i] < 74:
                        tags["direction"] = str(5 * int(look[i])) if look[i] < 72 else ("forward", "backward")[look[i] - 72]
                    out.append(((a - 18000000) / 1e5, (b - 9000000) / 1e5, tags))
    return out
