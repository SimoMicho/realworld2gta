"""End-to-end generation: location in, installable GTA V pack out."""
from __future__ import annotations

import dataclasses
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import shapely
import shapely.ops

from . import blocks, bridges, chart, climate, decals, facades, guide, life, night, preview, rooms, routes, santos, textures, world
from .export import clear, save, write_lists, write_pack, write_textures

split = blocks.split


def tiles_for(w):
    """Ground tiles of a map or of the part of it that gets built."""
    return blocks.tiles_for(w.core)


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
    return w.origin[0] + float(x), w.origin[1] + float(y), float(w.height(x, y)) + 1.0


def generate(w, out: Path, name: str = "rw2gta", progress=lambda *_: None) -> dict:
    """Run every stage. Millions of small live objects make the cyclic collector take half the time, so it is off."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        return _generate(w, out, name, progress)
    finally:
        if collecting:
            gc.enable()


def _built(w, out: Path, name: str, progress) -> list:
    """All blocks of the map, small ones in this process, else several at a time."""
    cores = blocks.cores(w)
    guide.of(w)                                              # ramps and highways reach over many blocks
    distant = w.x1 - w.x0 > blocks.DISTANT
    tris = preview.MAX_TRIANGLES // len(cores)
    if len(cores) == 1:
        made = [blocks.build(blocks.Job(w, name, name, out, tris, False), progress)]
        progress("Building navigation mesh", 0.0)
        for m in made:
            if m.nav:
                blocks.link(m.nav, [], out / "stream")
        return made
    climate.of(w)                                            # found once for the whole map
    grown = (blocks.SIDE + 2 * blocks.MARGIN) ** 2 / 1e6
    area = lambda c: c.area / 1e6
    total = w.extent.area / 1e6

    def view(core):
        v, o = w.view(core, blocks.MARGIN), w.options
        lamps = min(blocks.LAMPS, o.rooms * max(total, 1.0))
        v.options = dataclasses.replace(o, plants=round(o.plants * grown), cars=max(20, round(o.cars * area(core))), share=area(core),
                                        rooms=int(lamps * area(core) / total) if o.rooms else 0)
        return v
    jobs = ((blocks.Job(view(c), name, f"{name}{i:03d}", out, tris, distant),) for i, c in enumerate(cores))
    title = "Building the map in {} blocks".format(len(cores))
    progress(title, 0.0)
    made = blocks.run(blocks.build, jobs, len(cores), lambda n: progress(title, n / len(cores)))
    progress("Building navigation mesh", 0.0)
    near = [[o.rim for o, d in zip(made, cores) if d is not c and d.distance(c) < 1] for c in cores]
    linked = [(m.nav, rims, out / "stream") for m, rims in zip(made, near) if m.nav]
    blocks.run(blocks.link, linked, len(linked))
    return made


def _generate(w, out: Path, name: str, progress) -> dict:
    out = Path(out)
    stream = out / "stream"
    clear(stream)
    made = _built(w, out, name, progress)
    if len(made) > 1:                                        # the traffic needs to know the whole map, but only its pavements
        w.layers = {k: shapely.multipolygons([q for m in made for q in shapely.get_parts(shapely.get_parts(m.layers.get(k, shapely.Polygon()))) if q.geom_type == "Polygon"])
                    for k in ("sidewalk", "drive", "parking")}
        w.decks = bridges.decks(w)
    models = sum(1 for _ in stream.glob("*.ydr"))
    if models > blocks.MOST_MODELS:                          # the game would stop while loading, without a word
        raise ValueError(f"This map has {models} models and the game has room for {blocks.MOST_MODELS}. Please choose a smaller one.")
    save(stream, life.traffic_files(w, progress))
    progress("Drawing the town map", 0.0)
    save(stream, chart.files(w))
    x0, y0, x1, y1 = chart.extent(w)
    mats = sorted(set().union(*(m.materials for m in made)))
    sheets = w.sheets if len(made) == 1 else {}
    images = {m: sheets[m] if m in sheets else make_texture(m, climate.of(w)) for m in mats}
    write_textures(f"{name}_tex", images, stream)
    write_lists(name, {f"{name}_map" if len(made) == 1 else f"{m.prefix}_map": m.placed for m in made}, stream, w.origin)
    progress("Writing the preview", 0.0)
    preview.write(w, [out / "work" / f"{m.prefix}.preview" for m in made], images, out / "preview")
    shutil.rmtree(out / "work", ignore_errors=True)
    hidden = out / "hidden" if w.alone else None
    if hidden:
        progress("Making room for the map", 0.0)
        clear(hidden)
        santos.hide(stream, hidden)
    progress("Packing dlc.rpf", 0.9)
    path = write_pack(name, stream, out, hidden)
    if hidden:
        shutil.rmtree(hidden, ignore_errors=True)            # 17,000 small copies of what is inside the pack
    info = {"place": w.place, "lat": w.lat0, "lon": w.lon0, "size_m": [2 * w.half_w, 2 * w.half_h],
            "quality": w.options.name, "blocks": len(made), "reach": round(min(m.reach for m in made)),
            "spawn": spawn_point(w), "chart": [w.origin[0] + x0, w.origin[1] + y1, x1 - x0], "buildings": len(w.buildings),
            "alone": w.alone, "heights": [float(w.dem.min()), float(w.dem.max()) + max((b.height for b in w.buildings), default=0.0)], "rooms": sum(m.rooms for m in made), "roads": len(w.roads),
            "triangles": sum(m.triangles for m in made),
            "far_triangles": sum(m.far_triangles for m in made), "pack": str(path.relative_to(out)),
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
    if w.alone:
        info["plugin"] = info.get("plugin", []) + ["alone"]
    c = climate.of(w)
    info["climate"] = {"zone": c.zone, "kind": c.group, "weather": c.weather, "snow": c.winter}
    if c.weather:
        info["plugin"] = info.get("plugin", []) + ["weather " + c.weather]
    info["plugin"] = info.get("plugin", []) + [line for m in made for line in m.lines]
    (out / "streets.txt").write_text(routes.text(w, w.origin), "ascii")
    (out / "map.json").write_text(json.dumps(info, indent=2))
    progress("Done", 1.0)
    return info
