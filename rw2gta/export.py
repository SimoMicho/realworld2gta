"""Write GTA V Legacy assets and package them as a single-player dlc.rpf."""
from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np

from fivefury import (ArchetypeAssetType, BoundMaterial, BoundMaterialType, DlcPack, EntityDef, RpfArchive, Vector2,
                      Vector3, Vector4, Ybn, YdrMaterialInput, YdrMeshInput, Ymap, YmapEntityFlags, YmapLodLevel, Ytd, Ytyp,
                      build_bound_from_triangles, create_ydr)
from fivefury.dlc.content import DlcExecutionConditions
from fivefury.rpf.sources import RpfFileSource, RpfSourceKind
from fivefury.ydr.defs import YdrLod

from . import look, night, rsc, santos
from .mesh import MeshBuilder

ORIGIN = santos.SEA
SHADER = "default.sps"
# The clear water of the game's own swimming pools, with the values of its files. It has no texture and is drawn after solid things.
POOL_WATER = dict(shader="water_poolenv.sps", render_bucket=6, parameters={
    "FogColor": (0.2235, 0.4863, 0.5765, 0.075), "SpecularFalloff": 2000.0, "SpecularIntensity": 10.0, "RippleScale": 0.2, "RippleBumpiness": 0.5})


@dataclasses.dataclass
class Asset:
    name: str
    mesh: MeshBuilder
    centre: tuple[float, float]
    lod_dist: float
    far: MeshBuilder | None = None      # cheap version, drawn beyond `switch` metres
    switch: float = 300.0


def _v3(a):
    return [Vector3(*p) for p in np.asarray(a, float).tolist()]


def _mesh_inputs(mesh: MeshBuilder, c, mats: dict, plain=None):
    out, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    for mat, _, pos, uv, nrm, col, tris in mesh.merged():
        if mat == "x_solid":                                 # collision only
            continue
        p = pos - c
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        key, rich, lean = mat + (plain or ""), None, plain is not None
        if mat == "water":
            made = YdrMaterialInput(name=key, **POOL_WATER)
        elif mat == "d_glass":                               # a decal would swallow the light of the room behind it
            made = YdrMaterialInput(name=key, shader="alpha.sps", render_bucket=1, textures={"DiffuseSampler": mat})
        elif mat.startswith("d_"):
            made = YdrMaterialInput(name=key, shader="decal.sps", render_bucket=2, textures={"DiffuseSampler": mat})
        elif night.glow(mat):
            made = YdrMaterialInput(name=key, shader="emissivenight_geomnightonly.sps" if mat.startswith("n_") else "emissivenight.sps",
                                    textures={"DiffuseSampler": mat}, parameters={"emissiveMultiplier": night.glow(mat)})
        elif not lean and look.relief_of(mat):
            made = YdrMaterialInput(name=key, shader="normal.sps", textures={"DiffuseSampler": mat, "BumpSampler": mat + "_n"}, parameters=look.MATTE)
            rich = [Vector4(*q) for q in look.tangents(p, uv, nrm, tris).tolist()]
        elif not lean and look.shiny(mat):
            made = YdrMaterialInput(name=key, shader="spec.sps", textures={"DiffuseSampler": mat, "SpecSampler": mat + "_s"}, parameters=look.GLASS)
        else:
            made = YdrMaterialInput(name=key, shader=SHADER, textures={"DiffuseSampler": mat})
        mats.setdefault(key, made)
        out.append(YdrMeshInput(positions=_v3(p), indices=tris.ravel().tolist(), material=key, normals=_v3(nrm), tangents=rich,
                                texcoords=[[Vector2(*q) for q in uv.tolist()]], colours0=[tuple(q) for q in col.tolist()]))
    return out, lo, hi


def make_drawable(asset: Asset):
    """Drawable with the asset's mesh, and its far version as a second detail level."""
    c, mats = np.array((*asset.centre, 0.0)), {}
    near, lo, hi = _mesh_inputs(asset.mesh, c, mats)
    far = _mesh_inputs(asset.far, c, mats, "~") if asset.far is not None and asset.far.parts else None
    ydr = create_ydr(meshes=near, materials=list(mats.values()), name=asset.name, lod_distance=asset.switch if far else 9998.0)
    if far:
        ydr.model(far[0], lod=YdrLod.MEDIUM, lod_distance=9998.0)
        lo, hi = np.minimum(lo, far[1]), np.maximum(hi, far[2])
    return ydr, lo, hi


# rows of the game's procTagTable (procedural.meta): the 3D plants that grow around the player on this ground
PLANTS = {"GRASS": 148, "SOIL": 159}                         # MED_AM_Grass_Lush_SHORT, Forest_Grass


def make_collision(meshes: list[MeshBuilder], origin=ORIGIN):
    tris, idx, mats, lookup = [], [], [], {}
    off = np.array(origin)
    for mb in meshes:
        for _, collide, pos, _, _, _, t in mb.merged():
            if collide is None:
                continue
            k = lookup.setdefault(collide, len(lookup))
            if k == len(mats):
                mats.append(BoundMaterial(type=BoundMaterialType[collide], procedural_id=PLANTS.get(collide, 0)))
            v = _v3(pos + off)
            tris += [(v[a], v[b], v[c]) for a, b, c in t]
            idx += [k] * len(t)
    if not tris:
        return None
    return Ybn.from_bound(build_bound_from_triangles(tris, materials=mats, triangle_material_indices=idx))


@dataclasses.dataclass
class Placed:
    """What the lists of the pack say about a finished model."""
    name: str
    centre: tuple[float, float]
    lo: tuple
    hi: tuple
    lod_dist: float
    textures: str           # name of its texture dictionary


def save(stream: Path, files: dict[str, bytes]) -> None:
    stream.mkdir(parents=True, exist_ok=True)
    for fn, data in files.items():
        (stream / fn).write_bytes(data)


def write_models(assets: list[Asset], textures: str, stream: Path, progress=lambda *_: None) -> list[Placed]:
    out = []
    for i, a in enumerate(assets):
        progress("Writing models", i / len(assets))
        ydr, lo, hi = make_drawable(a)
        save(stream, {f"{a.name}.ydr": rsc.fix_registers(ydr.to_bytes())})
        out.append(Placed(a.name, a.centre, tuple(map(float, lo)), tuple(map(float, hi)), a.lod_dist, textures))
    return out


def write_collision(collisions: dict[str, list[MeshBuilder]], stream: Path, progress=lambda *_: None, origin=ORIGIN) -> None:
    for i, (key, meshes) in enumerate(collisions.items()):
        progress("Writing collision", i / len(collisions))
        ybn = make_collision(meshes, origin)
        if ybn is not None:
            ybn.validate().raise_for_errors()
            save(stream, {f"{key}.ybn": ybn.to_bytes()})


def write_lists(name: str, groups: dict[str, list[Placed]], stream: Path, origin=ORIGIN) -> None:
    """One .ytyp with all models, and a .ymap for each group of them."""
    ytyp, count = Ytyp(name=f"{name}_types"), 0
    for title, placed in groups.items():
        if not placed:
            continue
        ymap, lo_all, hi_all = Ymap(name=title), np.full(3, np.inf), np.full(3, -np.inf)
        for a in placed:
            lo, hi, count = np.array(a.lo), np.array(a.hi), count + 1
            mid = (lo + hi) / 2
            ytyp.archetype(a.name, lod_dist=a.lod_dist, flags=32, bb_min=Vector3(*lo), bb_max=Vector3(*hi),
                           bs_centre=Vector3(*mid), bs_radius=float(np.linalg.norm(hi - mid)), hd_texture_dist=a.lod_dist,
                           texture_dictionary=a.textures, asset_type=ArchetypeAssetType.DRAWABLE)
            pos = np.array(origin) + (*a.centre, 0.0)
            ymap.entity(a.name, position=Vector3(*map(float, pos)), lod_dist=a.lod_dist, guid=count,
                        flags=YmapEntityFlags.IS_FIXED, lod_level=YmapLodLevel.DEPTH_ORPHANHD)
            lo_all, hi_all = np.minimum(lo_all, lo + pos), np.maximum(hi_all, hi + pos)
        reach = max(a.lod_dist for a in placed)
        ymap.entities_extents_min, ymap.entities_extents_max = Vector3(*lo_all), Vector3(*hi_all)
        ymap.streaming_extents_min, ymap.streaming_extents_max = Vector3(*(lo_all - reach)), Vector3(*(hi_all + reach))
        ymap.build(auto_flags=True)
        save(stream, {f"{title}.ymap": ymap.to_bytes()})
    save(stream, {f"{name}_types.ytyp": ytyp.to_bytes()})


def clear(stream: Path) -> None:
    stream.mkdir(parents=True, exist_ok=True)
    for old in stream.iterdir():
        old.unlink()


def write_textures(title: str, textures: dict[str, np.ndarray], stream: Path) -> None:
    from .textures import to_gta
    save(stream, {f"{title}.ytd": rsc.ytd({k: to_gta(v) for k, v in (textures | look.extra_maps(textures)).items()})})


def export(name: str, assets: list[Asset], collisions: dict[str, list[MeshBuilder]], textures: dict[str, np.ndarray],
           out: Path, extra_files: dict[str, object] | None = None, progress=lambda *_: None) -> Path:
    """Build every asset, write loose copies under out/stream and the pack at out/dlcpacks/<name>/dlc.rpf."""
    missing = {m for a in assets for mesh in (a.mesh, a.far) if mesh for m, _ in mesh.parts} - set(textures) - {"x_solid"}
    if missing:
        raise ValueError(f"no texture for {sorted(missing)}")
    stream = out / "stream"
    clear(stream)
    write_textures(f"{name}_tex", textures, stream)
    placed = write_models(assets, f"{name}_tex", stream, progress)
    write_collision(collisions, stream, progress)
    write_lists(name, {f"{name}_map": placed}, stream)
    save(stream, extra_files or {})
    progress("Packing dlc.rpf", 0.9)
    return write_pack(name, stream, out)


# An archive counts its content in blocks of 512 bytes with 23 bits and finds names with 16 bits. Large maps are spread over several.
MOST_BYTES, MOST_NAMES = 1 << 30, 48_000


def _shelves(folder: Path) -> list[list[Path]]:
    shelves, size, names = [[]], 0, 0
    for f in sorted(folder.iterdir()):
        size, names = size + f.stat().st_size, names + len(f.name) + 1
        if shelves[-1] and (size > MOST_BYTES or names > MOST_NAMES):
            shelves.append([])
            size, names = f.stat().st_size, len(f.name) + 1
        shelves[-1].append(f)
    return shelves


def write_pack(name: str, stream: Path, out: Path, hidden: Path | None = None) -> Path:
    """Put all files of a folder into out/dlcpacks/<name>/dlc.rpf. They are copied piece by piece, never held in memory together.
    `hidden` is a folder of files that take the place of the game's own of the same name (santos.py). The game does that only for archives marked
    as overlay, and the last one wins. Rockstar's patches are enabled when the level loads (`$level`), so ours have to be as well."""
    shelves = _shelves(stream)
    own = len(shelves)
    shelves += _shelves(hidden) if hidden else []
    path = out / "dlcpacks" / name / "dlc.rpf"
    path.parent.mkdir(parents=True, exist_ok=True)
    need = 2.1 * sum(f.stat().st_size for s in shelves for f in s)
    if shutil.disk_usage(path.parent).free < need:
        raise OSError(f"Not enough free disk space for this map: {need / 1e9:.1f} GB are needed.")
    pack, made = DlcPack(name), []
    try:
        for i, shelf in enumerate(shelves):
            title = name if i == 0 else f"{name}_{i}"
            inner = RpfArchive.empty(f"{title}.rpf")
            for f in shelf:
                with open(f, "rb") as head:
                    kind = RpfSourceKind.RSC7 if head.read(4) == b"RSC7" else RpfSourceKind.RAW
                inner.file_path(f.name, RpfFileSource(f, kind))
            made.append(path.with_name(f"{title}.part"))
            inner.save(made[-1])
            pack.platform_rpf(f"levels/gta5/{title}.rpf", RpfFileSource(made[-1], RpfSourceKind.RPF7), map_data=True, overlay=bool(hidden))
        pack.ityp(f"%PLATFORM%/levels/gta5/{name}_types.ityp")  # loaded for good, so no _manifest.ymf is needed
        # Registered like Rockstar's own map patches (patchday27ng, dt_additions). A pack enabled in
        # GROUP_STARTUP loads its models, but the game never adds its placements and collision to the world.
        late = [f.filename for f in pack.content.data_files][own:len(shelves)]
        pack.change_set(f"{name.upper()}_AUTOGEN", group="GROUP_UPDATE_STREAMING").files_to_enable = [
            f.filename for f in pack.content.data_files if f.filename not in late]
        if late:
            hide = pack.change_set(f"{name.upper()}_HIDE", group="GROUP_UPDATE_STREAMING", enable_all=False)
            hide.files_to_enable, hide.execution_conditions = late, DlcExecutionConditions(generic_conditions="$level=MO_JIM_L11")
        pack.setup.pack_type, pack.setup.is_level_pack = "EXTRACONTENT_LEVEL_PACK", True
        pack.setup.order = 90
        pack.save_dlc_rpf(path)
    finally:
        for f in made:
            f.unlink(missing_ok=True)
    (out / "content.xml").write_bytes(pack.content.to_xml_bytes())
    (out / "setup2.xml").write_bytes(pack.setup.to_xml_bytes())
    return path
