"""Read an exported pack back from its binary files and bundle it for Blender.

usage: python devtools/preview_bundle.py out/dlcpacks/NAME/dlc.rpf bundle_dir [medium]
Reads the close-up detail level, or with "medium" the distant one where a model has it. Everything comes from the packed .ydr/.ytd/.ymap, never from the generator's memory, so
what Blender shows is what was exported. blender_view.py loads the result.
"""
import sys
from pathlib import Path

import numpy as np
from fivefury import jenk_hash, read_ydr, read_ymap, read_ytd
from fivefury.rpf.archive import RpfArchive


def bundle(pack: Path, out: Path, level: str = "high") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    inner = RpfArchive.from_path(pack).load_nested_archives(strict=True)[0]
    files = {e.name: e for e in inner.iter_entries()}
    drawables = {int(jenk_hash(n[:-4])): n for n in files if n.endswith(".ydr")}
    groups: dict[str, list] = {}
    for name, entry in files.items():
        if name.endswith(".ytd"):
            for tex in read_ytd(entry.read_standalone()).textures:
                tex.save_dds(out / f"{tex.name}.dds")
    for name in [n for n in files if n.endswith(".ymap")]:
        for ent in read_ymap(files[name].read_standalone()).entities:
            key = drawables.get(int(ent.archetype_name))
            if key is None:
                continue  # a game prop
            p = ent.position
            ydr = read_ydr(files[key].read_standalone())
            for mesh in list(ydr.iter_meshes(lod=level)) or ydr.iter_meshes(lod="high"):
                texture = mesh.texture_names[0] if mesh.texture_names else "none"
                groups.setdefault(texture, []).append(
                    (np.asarray(mesh.positions, np.float32) + np.array([p.x, p.y, p.z], np.float32),
                     np.asarray(mesh.texcoords[0], np.float32), np.asarray(mesh.indices, np.int32).reshape(-1, 3)))
    arrays, triangles = {}, 0
    for i, (texture, parts) in enumerate(sorted(groups.items())):
        offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        tris = np.concatenate([p[2] + o for p, o in zip(parts, offset)])
        arrays |= {f"{i}_name": np.array(texture), f"{i}_pos": np.concatenate([p[0] for p in parts]),
                   f"{i}_uv": np.concatenate([p[1] for p in parts]), f"{i}_tri": tris}
        triangles += len(tris)
    np.savez_compressed(out / "scene.npz", n=len(groups), **arrays)
    return {"materials": len(groups), "triangles": triangles}


if __name__ == "__main__":
    print(bundle(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]))
