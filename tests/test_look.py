"""Checks of relief, baked light, see-through layers and shader numbering. No network: python tests/test_look.py"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import decals, export, look, rsc, textures, world  # noqa: E402
from rw2gta.mesh import MeshBuilder  # noqa: E402


def test_tangents_like_the_game():
    pos, uv = np.array([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1.0)]), np.array([(0, 1), (1, 1), (1, 0), (0, 0.0)])
    n, tris = np.tile((0.0, -1, 0), (4, 1)), np.array([(0, 1, 2), (0, 2, 3)])
    t = look.tangents(pos, uv, n, tris)
    assert np.allclose(t[:, :3], (1, 0, 0))
    assert np.allclose(np.cross(n, t[:, :3]) * t[:, 3:], (0, 0, 1)), "up the picture, away from growing v"
    assert np.isfinite(look.tangents(pos, uv * 0, n, tris)).all()


def test_relief_points_the_right_way():
    img = np.full((64, 64, 3), 60, np.uint8)
    img[20:44, 20:44] = 200                                  # a raised stone
    n = look.normal_map(img, 2.0).astype(int)
    assert n[32, 43, 0] > 140 and n[32, 20, 0] < 115         # right side faces right
    assert n[20, 32, 1] > 140 and n[43, 32, 1] < 115         # top side faces up
    assert abs(n[5, 5] - (128, 128, 255)).max() <= 1


def test_shade():
    w = world.World.around(46, -123, 100)
    w.dem = np.zeros((21, 21)); w.dem_step = 5.0
    w.land = w.dem
    w.buildings.append(world.Building("b", box(0, 0, 10, 10), 6.0, 2, "house", True))
    g, b = MeshBuilder(), MeshBuilder()
    g.add("grass", [(-0.1, 5, 0), (-30, 5, 0), (-30, 9, 0)], [(0, 0)] * 3, [(0, 2, 1)], normals=[(0, 0, 1)] * 3)
    b.add("b_w_brick_red", [(0, 0, 0), (10, 0, 0), (10, 0, 6)], [(0, 0)] * 3, [(0, 1, 2)])
    look.shade(w, [g], [b], [None])
    near, far = (g.parts[("grass", "CONCRETE")][0][3][i] for i in (0, 1))
    assert near[0] < far[0] - 0.2 and near[1] < 0.1 and near[3] == 1
    wall = b.parts[("b_w_brick_red", "CONCRETE")][0][3]
    assert wall[0, 0] < wall[2, 0] < 0.9


def test_layers_and_shader_numbers():
    for name in decals.PICTURES:
        img = decals.texture(name)
        assert img.shape[2] == 4 and img[..., 3].min() < 5 and img[..., 3].max() > 100
        w, h, kind, mips = textures.to_gta(img)
        assert kind == "BC3" and len(mips[0]) == w * h
    assert decals.texture("d_fringe")[-1, :, 3].mean() < 30
    m = MeshBuilder()
    for mat in ("water", "grass", "b_win_white", "d_fringe", "b_t_white"):
        m.add(mat, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], normals=[(0, 0, 1)] * 3, collide=None)
    raw = zlib.decompress(rsc.fix_registers(export.make_drawable(export.Asset("x", m, (0, 0), 300))[0].to_bytes())[16:], -15)
    ptr = lambda at: struct.unpack_from("<Q", raw, at)[0] & 0x0FFFFFFF
    got, g = {}, ptr(0x10)
    for i in range(5):
        s = ptr(ptr(g + 0x10) + 8 * i)
        got[struct.unpack_from("<I", raw, s + 8)[0]] = [raw[ptr(s) + 16 * k + 1] for k in range(raw[s + 0x10])]
    H = lambda n: rsc.jenk_hash(n) & 0xFFFFFFFF              # as read from the game's own files
    assert got[H("water_poolenv")] == [197, 153, 152, 151, 149]
    assert got[H("normal")] == got[H("spec")] == [0, 2, *range(168, 159, -1)]
    assert got[H("decal")] == [0, *range(164, 159, -1)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
