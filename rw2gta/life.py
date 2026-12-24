"""Everything that makes the map alive: traffic paths, navigation mesh, vegetation, street furniture.

The files are independent of each other. Put a type into `DISABLED` to leave it out:
"props" (.ymap placements), "grass" (.ymap batches of 3D grass), "cars" (.ymap parked cars), "ynd" (traffic), "ynv" (pedestrians).
"""
from __future__ import annotations

import numpy as np
import shapely

from . import grass, navmesh, props, traffic
from .ground import CURB
from .props import MODELS  # noqa: F401  names of all game models in use, for checks inside the game

DISABLED: set[str] = set()


def surface_of(w):
    """Function (x, y) -> walkable height in local coordinates, kerb drop of carriageways included."""
    if hasattr(w, "surface"):
        return w.surface
    road = w.layers["road"]
    shapely.prepare(road)
    return lambda x, y: w.height(x, y) - CURB * shapely.contains_xy(road, np.asarray(x, float), np.asarray(y, float))


def build(w, tiles, name: str, progress=lambda *_: None) -> dict[str, bytes]:
    """Return extra files for the pack, by file name (.ynd, .ynv, .ymap). Positions are GTA coordinates."""
    from .export import ORIGIN
    surface, graph, files = surface_of(w), traffic.Graph(w), {}
    if not {"props", "cars"} <= DISABLED:
        progress("Planting trees and street furniture", 0.0)
        files |= props.build(w, graph, surface, ORIGIN, name,
                             props="props" not in DISABLED, cars="cars" not in DISABLED)
    if "grass" not in DISABLED:
        progress("Growing grass", 0.0)
        files |= grass.build(w, surface, ORIGIN, name)
    if "ynd" not in DISABLED:
        progress("Building traffic paths", 0.0)
        files |= traffic.build(w, graph, surface, ORIGIN)
    if "ynv" not in DISABLED:
        progress("Building navigation mesh", 0.0)
        files |= navmesh.build(w, surface, ORIGIN)
    return files
