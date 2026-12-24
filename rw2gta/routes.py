"""The street network for directions in the game: the plugin reads it from rw2gta.txt and finds the way to a waypoint.

It is separate from the path nodes of the traffic, which the game changes and splits for its own needs. Text, one item a line:

    names <count>       then one street name per line, ASCII only
    nodes <count>       then "x y" in GTA coordinates
    edges <count>       then "from to name km/h oneway points x y x y ...", the points being the bends in between
"""
from __future__ import annotations

import dataclasses
import unicodedata

import numpy as np
from shapely.geometry import LineString, box

from .roads import section, stations
from .traffic import components

SPEED = {"motorway": 100, "trunk": 80, "primary": 60, "secondary": 55, "tertiary": 50, "unclassified": 40, "residential": 35,
         "living_street": 15, "service": 12}
LETTERS = str.maketrans({"ß": "ss", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
                         "ı": "i", "þ": "th", "ð": "d", "’": "'", "–": "-", "~": "-"})


def plain(name: str) -> str:
    """A name in letters every font of the game has; empty if too little of it is left."""
    text = unicodedata.normalize("NFKD", name.translate(LETTERS)).encode("ascii", "ignore").decode()
    text = " ".join(text.split())[:48]
    letters = sum(c.isalpha() for c in name)
    return text if sum(c.isalpha() for c in text) >= 0.6 * letters else ""


def network(w):
    """(node positions, edges); an edge is (from, to, road, bends in between)."""
    x0, y0, x1, y1 = w.extent.bounds
    inside = box(x0, y0, x1, y1)
    ids: dict[object, int] = {}
    nodes, edges = [], []

    def node(key, p):
        if key not in ids:
            ids[key] = len(nodes)
            nodes.append(p)
        return ids[key]

    for k, r in enumerate(w.roads):
        if not r.drivable or r.tunnel or len(r.line) < 2:
            continue
        s = stations(r.line)
        if s[-1] < 0.5:
            continue
        at = {0.0: (k, 0), float(s[-1]): (k, 1)}
        for key, f in sorted(r.connectors, key=lambda c: c[1]):
            d = float(np.clip(f, 0, 1)) * s[-1]
            at[0.0 if d < 0.3 else float(s[-1]) if d > s[-1] - 0.3 else d] = key
        stops = sorted(at)
        for a, b in zip(stops, stops[1:]):
            line = LineString(section(r.line, a, b))
            if not line.intersects(inside):
                continue
            c = np.asarray(line.simplify(0.4).coords)
            edges.append((node(at[a], c[0]), node(at[b], c[-1]), r, c[1:-1]))
    return _useful(np.array(nodes).reshape(-1, 2), edges)


def _useful(nodes, edges, least=8):
    """Drop scraps without a link to the rest, and open one-way streets that lead off the map or in from its edge."""
    n = len(nodes)
    part = components(n, [(a, b) for a, b, *_ in edges] + [(b, a) for a, b, *_ in edges])
    size = np.bincount([part[a] for a, *_ in edges], minlength=n) if edges else np.zeros(n)
    big = [e for e in edges if size[part[e[0]]] >= least] or edges
    ring = components(n, [(a, b) for a, b, *_ in big] + [(b, a) for a, b, r, _ in big if not r.oneway])
    big = [(a, b, r if ring[a] == ring[b] or not r.oneway else dataclasses.replace(r, oneway=False), c) for a, b, r, c in big]
    used = sorted({i for a, b, *_ in big for i in (a, b)})
    new = {i: k for k, i in enumerate(used)}
    return nodes[used], [(new[a], new[b], r, c) for a, b, r, c in big]


def text(w, origin=(0.0, 0.0)) -> str:
    nodes, edges = network(w)
    names = sorted({plain(r.name) for _, _, r, _ in edges} | {""})
    index = {n: i for i, n in enumerate(names)}
    out = [f"names {len(names)}", *names, f"nodes {len(nodes)}"]
    out += [f"{x:.1f} {y:.1f}" for x, y in nodes + np.asarray(origin[:2])]
    out.append(f"edges {len(edges)}")
    for a, b, r, c in edges:
        bends = "".join(f" {x:.1f} {y:.1f}" for x, y in c + np.asarray(origin[:2]))
        out.append(f"{a} {b} {index[plain(r.name)]} {SPEED.get(r.cls, 30)} {int(r.oneway)} {len(c)}{bends}")
    return "\n".join(out) + "\n"
