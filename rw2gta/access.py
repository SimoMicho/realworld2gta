"""Ways into properties: which of them are streets of their own, and which are only the drive of a house.

The data calls nearly everything off the public street a "driveway", from the slab before a garage to the ring road of a hospital
with its own traffic lights. Drives of houses are paved like the pavement and the pavement runs on across them. All others are roads.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

from .lanes import MAIN

SLAB = 90.0                  # the drive of a house is not longer, all its branches together
HOMES = ("house", "shed", "apartments", "residential", "garage")
LANES_TWO = 6.4              # width of a named or signalled way with traffic in both directions


def settle(w) -> None:
    """Turn driveways that are roads into roads, named and signalled ones into streets. Works on `w.roads` in place."""
    joints: dict[str, list] = {}
    for r in w.roads:
        if r.drivable and not r.tunnel:
            for key, _ in r.connectors:
                joints.setdefault(key, []).append(r)
    todo = {id(r): r for r in w.roads if r.subclass == "driveway"}
    houses = shapely.STRtree([b.poly for b in w.buildings])
    while todo:
        group, queue = [], [todo.popitem()[1]]
        while queue:
            r = queue.pop()
            group.append(r)
            for key, _ in r.connectors:
                for o in joints.get(key, ()):
                    if id(o) in todo:
                        queue.append(todo.pop(id(o)))
        if not _private(w, group, joints, houses):
            for r in group:
                r.subclass = ""
                r.tags["entrance"] = "road"                  # a kerb with a gap, no pavement across it
    for r in w.roads:
        if r.cls == "service" and r.name and r.subclass in ("", "driveway") and r.tags.get("entrance"):
            _street(r)
    for r in _signalled(w, joints):
        _street(r)


def _private(w, group, joints, houses) -> bool:
    if any(r.oneway or r.name for r in group) or sum(LineString(r.line).length for r in group if len(r.line) > 1) > SLAB:
        return False
    own = {id(r) for r in group}
    if len({key for r in group for key, _ in r.connectors if any(id(o) not in own for o in joints.get(key, ()))}) > 1:
        return False                                         # it leads from one road to another
    if not len(houses.geometries):
        return True
    middle = shapely.union_all([LineString(r.line) for r in group if len(r.line) > 1])
    near = houses.nearest(middle)
    return near is None or w.buildings[near].kind in HOMES or houses.geometries[near].distance(middle) > 40


def _street(r) -> None:
    r.cls, r.subclass = "unclassified", ""
    r.tags["entrance"] = "road"
    if not r.oneway and "width" not in r.tags:
        r.width = max(r.width, LANES_TWO)


def _signalled(w, joints) -> list:
    """Service roads whose mouth has traffic lights: lights in the data that belong to no crossing of streets."""
    lights = [f for f in w.features if f.cls == "traffic_signals"]
    if not lights:
        return []
    crossings, mouths = [], []
    for key, roads in joints.items():
        main = {id(r): r for r in roads if r.cls in MAIN}
        if not main:
            continue
        r = next(iter(main.values()))
        p = _at(r, key)
        if sum(1 if f < 1e-6 or f > 1 - 1e-6 else 2 for o in main.values() for k, f in o.connectors if k == key) >= 3:
            crossings.append(p)
        mouths += [(p, o) for o in {id(o): o for o in roads}.values() if o.cls == "service" and o.subclass in ("", "driveway", "alley")]
    if not mouths:
        return []
    points, streets = np.array([p for p, _ in mouths]), np.array(crossings).reshape(-1, 2)
    out = {}
    for f in lights:
        at = np.array((f.x, f.y))
        far = np.hypot(*(points - at).T)
        k = int(far.argmin())
        if far[k] > 25 or len(streets) and np.hypot(*(streets - at).T).min() < max(30.0, 2 * far[k]) and far[k] > 4:
            continue
        for i in np.flatnonzero(np.hypot(*(points - points[k]).T) < 22):          # the way in and the way out
            out[id(mouths[i][1])] = mouths[i][1]
    return list(out.values())


def _at(r, key):
    return np.array(LineString(r.line).interpolate(next(f for k, f in r.connectors if k == key), normalized=True).coords[0])
