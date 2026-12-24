"""Makes rw2gta/assets/index/openbuildings.json: which list of height tiles covers which part of the world. Takes a minute, 250 MB.

    python tools/index_openbuildings.py
"""
import concurrent.futures as cf
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from rw2gta import openbuildings                             # noqa: E402

LIST = "https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o?maxResults=1000&prefix=v1/manifests/&fields=items(name),nextPageToken"
YEAR = "_2023_06_30.json"                                    # the newest there is


def _json(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def _row(name):
    at = [t["affineTransform"] for group in _json(openbuildings.STORE + "manifests/" + name)["tilesets"] for t in group["sources"]]
    x, y = [a["translateX"] for a in at], [a["translateY"] for a in at]
    return [name, int(name.split("_")[2]), min(x), min(y) - openbuildings.SPAN, max(x) + openbuildings.SPAN, max(y)]


if __name__ == "__main__":
    names, page = [], ""
    while page is not None:
        got = _json(LIST + (f"&pageToken={page}" if page else ""))
        names += [i["name"].rsplit("/", 1)[1] for i in got["items"] if i["name"].endswith(YEAR)]
        page = got.get("nextPageToken")
    with cf.ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(_row, names))
    openbuildings.INDEX.write_text(json.dumps(rows, separators=(",", ":")))
    print(len(rows), "lists")
