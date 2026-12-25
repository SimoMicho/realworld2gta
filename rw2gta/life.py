"""Everything that makes the map alive: traffic paths, navigation mesh, vegetation, street furniture.

The files are independent of each other. Put a type into `DISABLED` to leave it out:
"props" (.ymap placements), "grass" (.ymap batches of 3D grass), "cars" (.ymap parked cars), "ynd" (traffic), "ynv" (pedestrians).
"""
from __future__ import annotations

import sys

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


def block(w, name: str, progress=lambda *_: None) -> dict[str, bytes]:
    """Plants, street furniture, parked cars and grass of one block of the map, by file name."""
    surface, files = surface_of(w), {}
    if not {"props", "cars"} <= DISABLED:
        progress("Planting trees and street furniture", 0.0)
        files |= props.build(w, traffic.Graph(w), surface, w.origin, name,
                             props="props" not in DISABLED, cars="cars" not in DISABLED)
    if "grass" not in DISABLED:
        progress("Growing grass", 0.0)
        try:
            files |= grass.build(w, surface, w.origin, name)
        except shapely.errors.GEOSException as e:            # better a block without grass than no map after an hour
            print(f"{name}: no grass, {e}", file=sys.stderr)
    return files


def walkable(w, progress=lambda *_: None):
    """The navigation mesh of one block, a `navmesh.Part`."""
    if "ynv" in DISABLED:
        return None
    progress("Building navigation mesh", 0.0)
    return navmesh.part(w, surface_of(w), w.origin)


def traffic_files(w, progress=lambda *_: None) -> dict[str, bytes]:
    """The paths of the cars, always for the whole map. Without the finished ground, the heights of the streets have to do."""
    if "ynd" in DISABLED:
        return {}
    progress("Building traffic paths", 0.0)
    surface = surface_of(w) if getattr(w, "strata", None) or getattr(w, "land", None) is None else lambda x, y: w.sample(w.land, x, y) - CURB
    return traffic.build(w, traffic.Graph(w), surface, w.origin)


def build(w, tiles, name: str, progress=lambda *_: None) -> dict[str, bytes]:
    """All files of a map that is a single block (.ynd, .ynv, .ymap). Positions are GTA coordinates."""
    part = walkable(w, progress)
    return block(w, name, progress) | traffic_files(w, progress) | (navmesh.files(part) if part else {})
