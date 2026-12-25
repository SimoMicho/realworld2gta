"""End-to-end generation: location in, installable GTA V pack out."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import box

from . import buildings, chart, climate, decals, facades, ground, life, look, nature, night, people, preview, rooms, routes, signs, textures, world
from .export import ORIGIN, Asset, export
from .mesh import MeshBuilder

TILE = 150.0
FOREST = 215.0        # metres from which trees are simple shapes; the game draws its own up to 220
SPLIT = 2             # building tiles per ground tile side: details stream and switch in smaller pieces


def tiles_for(w):
    nx, ny = max(1, round(2 * w.half_w / TILE)), max(1, round(2 * w.half_h / TILE))
    xs, ys = np.linspace(-w.half_w, w.half_w, nx + 1), np.linspace(-w.half_h, w.half_h, ny + 1)
    return [box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(ny) for i in range(nx)]


def split(tile, n: int = SPLIT):
    """n x n equal parts of a tile."""
    x0, y0, x1, y1 = tile.bounds
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    return [box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(n) for i in range(n)]


def make_texture(name: str, weather=None) -> np.ndarray:
    """A picture by its name, in the colours of a `climate.Climate`."""
    if weather is not None:
        return climate.dress(name, make_texture(name), weather)
    if name == "d_glass":
        return rooms.glass()
    if name.startswith("n_"):
        return night.texture(name)
    if name.startswith("i_"):
        return rooms.texture(name)
    if name.startswith("d_"):
        return decals.texture(name)
    if name.startswith("b_"):
        return facades.texture(name)
    return textures.ground_texture(name)


def _speck(w, p) -> MeshBuilder:
    """A triangle under the ground: what is drawn while the game's own trees are there."""
    mb, z = MeshBuilder(), float(w.surface(p.x, p.y)) - 3
    mb.add("dirt", [(p.x, p.y, z), (p.x + 0.1, p.y, z), (p.x, p.y + 0.1, z)], [(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], collide=None)
    return mb


def spawn_point(w) -> tuple[float, float, float]:
    """A point in the middle of a street near the map centre, in GTA coordinates. Without streets on any way, else in the open."""
    own = [r for r in w.roads if not r.bridge and not r.tunnel and w.extent.contains(shapely.Point(r.line[len(r.line) // 2]))]
    for some in ([r for r in own if r.cls in world.STREETS], [r for r in own if r.drivable], own):
        if some:
            x, y = min((r.line[len(r.line) // 2] for r in some), key=lambda p: np.hypot(*p))
            break
    else:
        free = w.extent.buffer(-20).difference(shapely.union_all([b.poly.buffer(2) for b in w.buildings] + [w.water]))
        x, y = shapely.ops.nearest_points(free, shapely.Point(0, 0))[0].coords[0] if not free.is_empty else (0.0, 0.0)
    return ORIGIN[0] + float(x), ORIGIN[1] + float(y), float(w.height(x, y)) + 1.0


def generate(w, out: Path, name: str = "rw2gta", progress=lambda *_: None) -> dict:
    """Run every stage. Millions of small live objects make the cyclic collector take half the time, so it is off."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        return _generate(w, out, name, progress)
    finally:
        if collecting:
            gc.enable()


def _generate(w, out: Path, name: str, progress) -> dict:
    out = Path(out)
    tiles = tiles_for(w)
    g = ground.build(w, tiles, progress)
    parts = [p for t in tiles for p in split(t)]
    near, far = buildings.build(w, parts, progress), buildings.build_lod(w, parts, progress)
    decals.build(w, tiles, g)
    signs.build(w, tiles, g)
    look.shade(w, g, near, far)
    rooms.light(near)
    night.paint([*near, *far])
    assets, coll = [], {}
    for i, t in enumerate(tiles):
        c = (t.centroid.x, t.centroid.y)
        if g[i].parts:
            assets.append(Asset(f"{name}_g{i:03d}", g[i], c, 1800.0))
        mine = range(i * SPLIT ** 2, (i + 1) * SPLIT ** 2)
        for k in mine:
            if near[k].parts:
                p = parts[k].centroid
                assets.append(Asset(f"{name}_b{k:04d}", near[k], (p.x, p.y), 1200.0, far[k], w.options.detail))
        # the far version is the collision shape; near ones add what one can stand on
        coll[f"{name}_c{i:03d}"] = [g[i], *(m for k in mine for m in (near[k], far[k]))]
    extra = life.build(w, tiles, name, progress)
    for k, mesh in enumerate(nature.far_trees(w, parts)):
        if mesh.parts:
            p = parts[k].centroid
            assets.append(Asset(f"{name}_t{k:04d}", _speck(w, p), (p.x, p.y), 1800.0, mesh, FOREST))
    progress("Drawing the town map", 0.0)
    extra |= chart.files(w)
    x0, y0, x1, y1 = chart.extent(w)
    mats = sorted({m for a in assets for mesh in (a.mesh, a.far) if mesh for m, _ in mesh.parts if m != rooms.SOLID})
    images = {m: w.sheets[m] if m in w.sheets else make_texture(m, climate.of(w)) for m in mats}
    progress("Writing the preview", 0.0)
    preview.write(w, assets, images, out / "preview")
    path = export(name, assets, coll, images, out, extra_files=extra, progress=progress)
    info = {"place": w.place, "lat": w.lat0, "lon": w.lon0, "size_m": [2 * w.half_w, 2 * w.half_h],
            "quality": w.options.name,
            "spawn": spawn_point(w), "chart": [ORIGIN[0] + x0, ORIGIN[1] + y1, x1 - x0], "buildings": len(w.buildings),
            "rooms": sum(len(p.rooms) for p in w.building_plans[1]), "roads": len(w.roads),
            "triangles": sum(a.mesh.triangle_count for a in assets),
            "far_triangles": sum((a.far or a.mesh).triangle_count for a in assets), "pack": str(path.relative_to(out)),
            "attribution": "Map data (c) OpenStreetMap contributors, Overture Maps Foundation (ODbL). "
                           "Elevation: Terrain Tiles (Mapzen/Tilezen; SRTM, 3DEP, GMTED2010 courtesy of USGS and others). "
                           + ("Copernicus DEM GLO-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS "
                              "by the European Union and ESA; all rights reserved. " if w.copernicus else "")
                           + ("Tree heights: Meta and World Resources Institute (CC BY 4.0). " if w.canopy else "")
                           + ("Land cover: ESA WorldCover 2021, contains modified Copernicus Sentinel data (CC BY 4.0). " if w.landcover else "")
                           + ("Ground colours: contains modified Copernicus Sentinel data. " if getattr(w, "tones", None) else "")
                           + "Climate zones: Rubel et al. 2017."
                           + (" Colours measured in: " + "; ".join(dict.fromkeys(w.credits)) + "." if w.credits else "")}
    if -125 < w.lon0 < -66 and 24 < w.lat0 < 50 or -8 < w.lon0 < 2 and 50 < w.lat0 < 61:           # USA, Great Britain
        info["plugin"] = ["miles"]
    c = climate.of(w)
    info["climate"] = {"zone": c.zone, "kind": c.group, "weather": c.weather, "snow": c.winter}
    if c.weather:
        info["plugin"] = info.get("plugin", []) + ["weather " + c.weather]
    info["plugin"] = info.get("plugin", []) + rooms.lamps(w, ORIGIN) + people.lines(w, ORIGIN)
    (out / "streets.txt").write_text(routes.text(w, ORIGIN), "ascii")
    (out / "map.json").write_text(json.dumps(info, indent=2))
    progress("Done", 1.0)
    return info
