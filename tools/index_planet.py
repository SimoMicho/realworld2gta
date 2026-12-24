"""Index the ways of an OpenStreetMap planet file, for `rw2gta/osm.py`. Takes some minutes and downloads about 4 GB.

usage: python tools/index_planet.py [planet/pbf/2026/planet-261221.osm.pbf]     without a name: the newest one
Writes rw2gta/assets/index/planet.npz: the file's key and size, and first way id and position of each block of ways.
"""
import concurrent.futures as cf
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import osm  # noqa: E402
from rw2gta.overture import _get  # noqa: E402

HEAD, WORKERS = 160 << 10, 48


def first(url, at, size):
    """(kind of the block at `at`, its first id, where the next one starts)."""
    d = _get(url, (at, min(at + HEAD, size) - 1))
    body, length = osm.header(d, 0)
    end = at + body + length
    packed, start = osm.packed(d[body:])
    unzip = zlib.decompressobj()
    x, have = unzip.decompress(d[body + start:]), len(d)
    while True:
        found = osm.first_id(x)
        if found or have >= end - at:
            return (*(found or (0, 0)), end)
        more = _get(url, (at + have, min(at + have + HEAD, end) - 1))
        have += len(more)
        x += unzip.decompress(more)


def sync(url, at, size):
    """Start of the first block after `at`."""
    d = _get(url, (at, min(at + (6 << 20), size) - 1))
    p = d.find(osm.MARK)
    return at + p - 4 if p >= 4 else size


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else osm.newest()
    url = f"{osm.BUCKET}/{key}"
    about = {}
    _get(url, (0, 0), about)
    size = int(about["content-range"].split("/")[1])

    def border(kind):
        """Position close before the first block of this kind or a later one."""
        lo, hi = 0, size
        while hi - lo > 64 << 20:
            mid = (lo + hi) // 2
            at = sync(url, mid, size)
            lo, hi = (mid, hi) if at < size and first(url, at, size)[0] < kind else (lo, mid)
        return lo

    a, b = border(3), min(border(4) + (80 << 20), size)
    print(key, size, "ways between", a, b, flush=True)
    cuts = np.linspace(a, b, WORKERS * 4 + 1).astype(int)

    def walk(i):
        out, at = [], sync(url, int(cuts[i]), size)
        while at < cuts[i + 1]:
            kind, number, after = first(url, at, size)
            if kind == 3:
                out.append((number, at, after))
            at = after
        return out

    rows = []
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for n, got in enumerate(pool.map(walk, range(len(cuts) - 1))):
            rows += got
            print(n + 1, "of", len(cuts) - 1, len(rows), flush=True)
    rows = np.array(sorted(set(rows)))
    assert (np.diff(rows[:, 0]) > 0).all() and (rows[1:, 1] == rows[:-1, 2]).all(), "blocks are missing"
    osm.SHIPPED.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(osm.SHIPPED, key=key, size=size, ids=rows[:, 0], starts=np.diff(rows[:, 1], prepend=0), end=rows[-1, 2])
    print("done", len(rows))


if __name__ == "__main__":
    main()
