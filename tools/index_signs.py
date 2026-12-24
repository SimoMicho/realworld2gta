"""Collect the single road signs of an OpenStreetMap planet file, for `osm.signs`. Reads all nodes: about 65 GB, half an hour.

usage: python tools/index_signs.py WORK_FOLDER     goes on where it stopped; uses the planet file `index_planet.py` has indexed
Writes rw2gta/assets/index/signs.npz: place, kind and direction of every sign `osm.sign_kind` knows, sorted by map cell.
Prints the most frequent signs it leaves out.
"""
import collections
import concurrent.futures as cf
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import osm  # noqa: E402
from rw2gta.overture import _get  # noqa: E402

PART, WORKERS = 48 << 20, 20
KEEP = {b"traffic_sign", b"traffic_sign:direction", b"direction", b"maxspeed"}


def numbers(x, span):
    """All integers of a packed field at once."""
    b = np.frombuffer(x, np.uint8, span[1] - span[0], span[0])
    last = np.flatnonzero(b < 128)
    if not len(last):
        return np.zeros(0, np.int64)
    first = np.append(0, last[:-1] + 1)
    size = last - first + 1
    out = np.zeros(len(last), np.uint64)
    for k in range(int(size.max())):
        on = np.flatnonzero(size > k)
        out[on] |= (b[first[on] + k] & 127).astype(np.uint64) << np.uint64(7 * k)
    return out.astype(np.int64)


def signed(n):
    return (n >> 1) ^ -(n & 1)


def signs(x):
    """[(longitude, latitude, tags)] of the nodes of an unpacked block with a traffic_sign tag."""
    texts, groups, scale, south, west = [], [], 100, 0, 0
    for f, v in osm._fields(x):
        if f == 1:
            texts = [bytes(x[a:b]) for _, (a, b) in osm._fields(x, *v)]
        elif f == 2:
            groups.append(v)
        elif f == 17:
            scale = v
        elif f == 19:
            south = v
        elif f == 20:
            west = v
    if b"traffic_sign" not in texts:
        return []
    mark, out = texts.index(b"traffic_sign"), []
    for g in groups:
        for kind, span in osm._fields(x, *g):
            if kind != 2:
                continue
            dense = dict(osm._fields(x, *span))
            if 10 not in dense:
                continue
            kv = numbers(x, dense[10])
            ends = np.flatnonzero(kv == 0)
            starts = np.append(0, ends[:-1] + 1)
            spots = np.flatnonzero(kv == mark)
            node = np.searchsorted(ends, spots)
            node = np.unique(node[(spots - starts[node]) % 2 == 0])
            if not len(node):
                continue
            lat, lon = (np.cumsum(signed(numbers(x, dense[f]))) for f in (8, 9))
            for i in node:
                pairs = kv[starts[i]:ends[i]].reshape(-1, 2)
                tags = {texts[k].decode(): texts[q].decode() for k, q in pairs if texts[k] in KEEP}
                out.append(((west + scale * int(lon[i])) / 1e9, (south + scale * int(lat[i])) / 1e9, tags))
    return out


def scan(url, a, b, store):
    """Signs of the blocks that begin between a and b."""
    if store.exists():
        return
    d = _get(url, (a, b + (2 << 20)))
    p, out = d.find(osm.MARK) - 4, []
    while a + p < b:
        body, length = osm.header(d, p)
        while body + length > len(d) or len(d) < body + length + 256:
            d += _get(url, (a + len(d), a + len(d) + (2 << 20)))
        end, start = osm.packed(memoryview(d)[body:body + length])
        out += signs(zlib.decompress(memoryview(d)[body + start:body + end]))
        p = body + length
        if p + 4 >= len(d):
            d += _get(url, (a + len(d), a + len(d) + (2 << 20)))
    part = store.with_suffix(".part")
    part.write_bytes(pickle.dumps(out))
    part.replace(store)


def pack(found):
    left, kinds, rows = collections.Counter(), {}, []
    for lon, lat, tags in found:
        kind = osm.sign_kind(tags)
        if kind is None:
            left[tags["traffic_sign"]] += 1
            continue
        way, look = tags.get("direction"), osm.facing(tags)
        # 0..71 the bearing in steps of 5 degrees, then along or against the road, or unknown
        look = int(look / 5 + 0.5) % 72 if look is not None else {"forward": 72, "backward": 73}.get(way, 74)
        rows.append((round(lon * 1e5), round(lat * 1e5), kinds.setdefault(kind, len(kinds)), look))
    x, y, kind, look = np.array(rows).T
    cell = (y + 9000000) // osm.CELL * 40000 + (x + 18000000) // osm.CELL
    order = np.lexsort((x, y, kind, cell))
    x, y, kind, look, cell = (v[order] for v in (x, y, kind, look, cell))
    cells, first = np.unique(cell, return_index=True)
    np.savez_compressed(osm.SIGNS, cells=np.diff(cells, prepend=0).astype(np.uint32), counts=np.diff(np.append(first, len(x))).astype(np.uint32),
                        x=((x + 18000000) % osm.CELL).astype(np.uint16), y=((y + 9000000) % osm.CELL).astype(np.uint16),
                        kind=kind.astype(np.uint8 if len(kinds) < 256 else np.uint16), look=look.astype(np.uint8), kinds=np.array(list(kinds)))
    print(len(rows), "signs kept,", sum(left.values()), "left out", osm.SIGNS.stat().st_size, "bytes")
    print(left.most_common(150))


def main():
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    with np.load(osm.SHIPPED) as f:
        url, end = f"{osm.BUCKET}/{f['key']}", int(f["starts"][0])
    jobs = [(url, a, min(a + PART, end), work / f"{a}.pkl") for a in range(0, end, PART)]
    with cf.ProcessPoolExecutor(WORKERS) as pool:
        todo = [pool.submit(scan, *j) for j in jobs]
        for n, t in enumerate(cf.as_completed(todo), 1):
            t.result()
            if n % 20 == 0:
                print(n, "of", len(jobs), flush=True)
    pack([s for j in jobs for s in pickle.loads(j[3].read_bytes())])


if __name__ == "__main__":
    main()
