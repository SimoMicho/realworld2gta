"""Ground surface: terrain, water beds, carriageways, sidewalks and curbs.

The plane is partitioned into non-overlapping polygons (road / sidewalk / land use),
cut by a regular grid so the surface follows the terrain, and triangulated. Roads sit
CURB metres below their surroundings, with vertical curb faces along the boundary.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from .mesh import MeshBuilder, triangulate
from .world import STREETS, World

CURB = 0.14
CELL = 10.0
SIDEWALK = 2.2
GREEN = {"park", "grass", "garden", "forest", "wood", "meadow", "grave_yard", "cemetery", "golf_course",
         "recreation_ground", "pitch", "playground", "scrub", "wetland", "farmland", "orchard", "village_green"}
PAVED = {"retail", "commercial", "industrial", "parking", "pedestrian", "plaza"}


def _layers(w: World):
    ext = w.extent
    land = ext.difference(w.water)
    roads = unary_union([LineString(r.line).buffer(r.width / 2, cap_style="round", quad_segs=4)
                         for r in w.roads if r.drivable and not r.tunnel and not r.bridge]).intersection(land)
    roads = roads.simplify(0.15).buffer(0)
    walks = unary_union([LineString(r.line).buffer(r.width / 2 + SIDEWALK, quad_segs=4)
                         for r in w.roads if r.cls in STREETS and not r.tunnel and not r.bridge]
                        + [LineString(r.line).buffer(r.width / 2, quad_segs=2) for r in w.roads
                           if r.cls in ("footway", "pedestrian", "cycleway", "path", "steps")
                           and not r.tunnel and not r.bridge])
    walks = walks.intersection(land).difference(roads).simplify(0.1).buffer(0)
    rest = land.difference(roads).difference(walks)
    green = unary_union([a.poly for a in w.areas if a.cls in GREEN]).intersection(rest)
    paved = unary_union([a.poly for a in w.areas if a.cls in PAVED]).intersection(rest).difference(green)
    lawn = rest.difference(green).difference(paved)
    return [("road", roads, "TARMAC", 6.0), ("sidewalk", walks, "CONCRETE_PAVEMENT", 3.0),
            ("grass", unary_union([green, lawn]), "GRASS", 8.0), ("concrete", paved, "CONCRETE", 6.0),
            ("seabed", ext.intersection(w.water), "SAND_UNDERWATER", 10.0)]


def surface_z(w: World, layer: str, x, y):
    return w.height(x, y) - (CURB if layer == "road" else 0.0)


def _cells(tile):
    x0, y0, x1, y1 = tile.bounds
    xs, ys = np.arange(x0, x1 - 1e-6, CELL), np.arange(y0, y1 - 1e-6, CELL)
    return [box(x, y, min(x + CELL, x1), min(y + CELL, y1)) for x in xs for y in ys]


def build(w: World, tiles: list[Polygon], progress=lambda *_: None) -> list[MeshBuilder]:
    layers = _layers(w)
    w.layers = {n: g for n, g, *_ in layers}
    out = []
    for i, tile in enumerate(tiles):
        progress("Building ground", i / len(tiles))
        mb = MeshBuilder()
        cells = _cells(tile)
        for name, full, col, uv in layers:
            geom = shapely.make_valid(full.intersection(tile))   # clip first: city-wide polygons are slow to cut
            if geom.is_empty:
                continue
            shapely.prepare(geom)
            pieces = shapely.intersection(np.array(cells), geom)
            for g in shapely.get_parts(pieces):
                if g.geom_type != "Polygon" or g.area < 1e-3:
                    continue
                xy, tris = triangulate(g)
                if not len(tris):
                    continue
                z = surface_z(w, name, xy[:, 0], xy[:, 1])
                e = 1.0
                nx = (w.height(xy[:, 0] - e, xy[:, 1]) - w.height(xy[:, 0] + e, xy[:, 1])) / (2 * e)
                ny = (w.height(xy[:, 0], xy[:, 1] - e) - w.height(xy[:, 0], xy[:, 1] + e)) / (2 * e)
                mb.add(name, np.column_stack((xy, z)), xy / uv, tris,
                       normals=np.column_stack((nx, ny, np.ones(len(xy)))), collide=col)
            if name == "road":
                _curbs(w, mb, full, tile, cells)
        out.append(mb)
    return out


def _curbs(w, mb, roads, tile, cells):
    edge = roads.boundary.intersection(tile)
    # do not raise a curb where the road is cut by the map edge
    edge = edge.difference(w.extent.boundary.buffer(0.05))
    grid = unary_union([c.boundary for c in cells])
    near = roads.intersection(tile.buffer(1.0))
    shapely.prepare(near)
    segs = [np.asarray(s.coords)[:, :2] for s in shapely.get_parts(edge.difference(grid)) if s.geom_type == "LineString"]
    if not segs:
        return
    a = np.concatenate([c[:-1] for c in segs])
    b = np.concatenate([c[1:] for c in segs])
    d = b - a
    ln = np.hypot(d[:, 0], d[:, 1])
    keep = ln > 0.02
    a, b, d, ln = a[keep], b[keep], d[keep], ln[keep]
    nrm = np.column_stack((-d[:, 1], d[:, 0])) / ln[:, None]
    m = (a + b) / 2 + nrm * 0.03
    flip = ~shapely.contains_xy(near, m[:, 0], m[:, 1])
    a[flip], b[flip] = b[flip].copy(), a[flip].copy()
    nrm[flip] *= -1                                        # normals face the carriageway
    za, zb = w.height(a[:, 0], a[:, 1]), w.height(b[:, 0], b[:, 1])
    n = len(a)
    pos = np.stack((np.column_stack((b, zb - CURB)), np.column_stack((a, za - CURB)),
                    np.column_stack((a, za)), np.column_stack((b, zb))), 1).reshape(-1, 3)
    u = ln / 2
    uv = np.stack((np.zeros((n, 2)), np.column_stack((u, np.zeros(n))), np.column_stack((u, np.ones(n))),
                   np.column_stack((np.zeros(n), np.ones(n)))), 1).reshape(-1, 2)
    base = np.arange(n)[:, None] * 4
    tris = np.concatenate((base + (0, 1, 2), base + (0, 2, 3)))
    mb.add("curb", pos, uv, tris, normals=np.repeat(np.column_stack((nrm, np.full(n, 0.3))), 4, axis=0), collide="CONCRETE")
