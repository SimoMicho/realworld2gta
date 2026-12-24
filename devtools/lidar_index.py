"""Make rw2gta/assets/lidar.json.gz, the outlines of the open laser scans of the USA.
usage: python devtools/lidar_index.py   (downloads 9 MB; run again when USGS adds scans)"""
import gzip
import json
import re
import urllib.request
from pathlib import Path

import shapely
from shapely.geometry import shape

URL = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
out = []
for f in json.load(urllib.request.urlopen(URL))["features"]:
    name = f["properties"]["name"]
    year = max((int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", name)), default=0) or \
        max((2000 + int(y) for y in re.findall(r"_[A-D](\d\d)(?!\d)", name)), default=0)
    parts = shapely.get_parts(shape(f["geometry"]).buffer(0).simplify(0.01).buffer(0))
    rings = [[round(v * 100) for p in q.exterior.coords[:-1] for v in p] for q in parts if q.geom_type == "Polygon" and q.area > 2e-4]
    if rings:
        out.append([name, year, rings])
raw = gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9, mtime=0)
(Path(__file__).resolve().parents[1] / "rw2gta/assets/lidar.json.gz").write_bytes(raw)
print(len(out), "scans,", len(raw) // 1000, "KB")
