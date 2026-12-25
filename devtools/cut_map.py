"""usage: python cut_map.py <app folder> OLD_dlc.rpf OLD_rw2gta.txt OUT_FOLDER METRES     cut the middle out of a finished large map.

For a map that is too large for the game, without generating it again. Whole blocks of 600 m are left out, so METRES has to leave a whole
number of them on every side. Writes OUT_FOLDER/dlc.rpf and rw2gta.txt; the old files are only read. Needs no network and little memory.
Traffic paths and walking mesh stay in one piece, because their links lead across the cut; outside, no cars and people appear.
"""
import re
import shutil
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from fivefury.hashing import jenk_hash  # noqa: E402
from fivefury.ytyp import read_ytyp  # noqa: E402

from rw2gta import export, rsc, santos, textures  # noqa: E402
from rw2gta.blocks import SIDE  # noqa: E402

OLD, TEXT, OUT, SIZE = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5])
NAME = "rw2gta"


def table(f, base):
    """(name, place, stored, flags) of every file of a plain archive."""
    f.seek(base)
    magic, n, names_len, enc = struct.unpack("<4s3I", f.read(16))
    assert magic == b"7FPR" and enc == 0x4E45504F
    shift = names_len >> 28 & 7
    toc, names = f.read(n * 16), f.read(names_len & 0xFFFFFFF)
    for i in range(n):
        low, a, b = struct.unpack_from("<QII", toc, i * 16)
        if low >> 32 == 0x7FFFFF00:
            continue
        s = (low & 0xFFFF) << shift
        yield names[s:names.index(b"\0", s)].decode(), base + (low >> 40 & 0x7FFFFF) * 512, low >> 16 & 0xFFFFFF, a, b, low >> 63


def patch(data: bytes, change) -> bytes:
    """Change bytes of a resource without moving anything."""
    system = bytearray(zlib.decompress(data[16:], -15))
    change(system)
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return data[:16] + z.compress(bytes(system)) + z.flush()


at = lambda s, p: struct.unpack_from("<Q", s, p)[0] & 0xFFFFFFF


def quiet_paths(s, inside):
    """Switch off the traffic nodes outside."""
    first, count = at(s, 0x10), struct.unpack_from("<I", s, 0x18)[0]
    for i in range(count):
        p = first + 40 * i
        x, y = (v / 4 for v in struct.unpack_from("<2h", s, p + 0x1C))
        if not inside(x, y):
            s[p + 0x24] |= 0x90                              # SWITCHED_OFF and its original
            s[p + 0x27] &= 0xF0                              # density


def quiet_walks(s, _=None):
    """Nobody appears on this cell of the walking mesh."""
    head = at(s, 0x118)
    parts, n = at(s, head + 0x10), struct.unpack_from("<I", s, head + 0x20)[0]
    for k in range(n):
        first, count = at(s, parts + 16 * k), struct.unpack_from("<I", s, parts + 16 * k + 8)[0]
        for i in range(count):
            p = first + 48 * i + 36
            struct.pack_into("<I", s, p, struct.unpack_from("<I", s, p)[0] & ~(7 << 14 | 1 << 9))


def picture(data: bytes, a: float, b: float) -> bytes:
    """The part a..b of the town map, in both directions."""
    from fivefury.ytd import read_ytd
    t = next(t for t in read_ytd(data).textures if t.name == "chart")
    n = t.width
    raw = np.frombuffer(bytes(t.data)[:n * n // 2], "<u2").reshape(n // 4, n // 4, 4)      # BC1, blocks of 4 x 4 points
    i, j = round(a * n / 4), round(b * n / 4)
    raw = raw[i:j, i:j]
    c = raw[..., :2].astype(np.int32)
    rgb = np.stack([(c >> 11) * 255 // 31, (c >> 5 & 63) * 255 // 63, (c & 31) * 255 // 31], -1)
    four = (c[..., 0] > c[..., 1])[..., None]
    p, q = rgb[..., 0, :], rgb[..., 1, :]
    pal = np.stack([p, q, np.where(four, (2 * p + q) // 3, (p + q) // 2), np.where(four, (p + 2 * q) // 3, 0)], -2)
    bits = raw[..., 2].astype(np.uint32) | raw[..., 3].astype(np.uint32) << 16
    pick = np.stack([bits >> 2 * k & 3 for k in range(16)], -1)
    img = np.take_along_axis(pal, pick[..., None].astype(int), -2).reshape(j - i, j - i, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(4 * (j - i), 4 * (j - i), 3)
    from PIL import Image
    img = Image.fromarray(img.astype("u1")).resize((n, n), Image.LANCZOS)
    img.save(OUT / "town map.png")
    return rsc.ytd({"chart": textures.to_gta(np.asarray(img))})


def streets(lines, inside) -> list[str]:
    """The street network with only the edges inside."""
    i = next(k for k, line in enumerate(lines) if line.startswith("names "))
    head, names = lines[:i], lines[i + 1:i + 1 + int(lines[i].split()[1])]
    i += 1 + len(names)
    nodes = lines[i + 1:i + 1 + int(lines[i].split()[1])]
    i += 1 + len(nodes)
    edges = [e.split() for e in lines[i + 1:i + 1 + int(lines[i].split()[1])]]
    fits = [inside(*map(float, n.split())) for n in nodes]
    edges = [e for e in edges if fits[int(e[0])] and fits[int(e[1])]]
    used = sorted({int(v) for e in edges for v in e[:2]})
    new = {str(v): str(k) for k, v in enumerate(used)}
    return [*head, f"names {len(names)}", *names, f"nodes {len(used)}", *(nodes[v] for v in used), f"edges {len(edges)}",
            *(" ".join([new[e[0]], new[e[1]], *e[2:]]) for e in edges)]


lines = TEXT.read_text("ascii").splitlines()
west, north, old = map(float, lines[2].split())
gap, blocks = (old - SIZE) / 2, round(old / SIDE)
off = round(gap / SIDE)
assert gap > 0 and abs(off * SIDE - gap) < 0.01, "that leaves no whole blocks"
x0, x1, y0, y1 = west + gap, west + gap + SIZE, north - gap - SIZE, north - gap
inside = lambda x, y: x0 <= x <= x1 and y0 <= y <= y1
keep = {f"{NAME}{j * blocks + i:03d}" for j in range(off, blocks - off) for i in range(off, blocks - off)}
print("blocks", len(keep), "of", blocks ** 2, "area", x0, y0, x1, y1, flush=True)

stream, hidden = OUT / "stream", OUT / "hidden"
export.clear(stream)
export.clear(hidden)
tally = {}
with open(OLD, "rb") as f:
    inner = [e for e in table(f, 0) if e[0].endswith(".rpf")]
    inner.sort(key=lambda e: int((re.findall(r"_(\d+)\.", e[0]) or [0])[0]))
    files = []
    for e in inner:                                          # the list of models comes last, then the empty files for Los Santos
        files += table(f, e[1])
        if any(n[0] == f"{NAME}_types.ytyp" for n in files):
            break
    models = {jenk_hash(e[0][:-4]) for e in files if e[0].endswith(".ydr") and e[0][:len(NAME) + 3] in keep}      # the list knows only hashes
    for name, place, stored, a, b, resource in files:
        block = re.match(rf"({NAME}\d{{3}})_", name)
        if block and block[1] not in keep:
            continue
        assert resource and stored != 0xFFFFFF, name
        f.seek(place)
        data = f.read(stored)
        assert data[:4] == b"RSC7" and struct.unpack_from("<2I", data, 8) == (a, b), name
        if name.startswith("nodes"):
            data = patch(data, lambda s: quiet_paths(s, inside))
        elif name.startswith("navmesh"):
            x, y = (-6000 + 50 * int(v) + 75 for v in re.findall(r"\d+", name))
            if not inside(x, y):
                data = patch(data, quiet_walks)
        elif name == f"{NAME}_types.ytyp":
            types = read_ytyp(data)
            before = len(types.archetypes)
            types.archetypes = [t for t in types.archetypes if int(t.name) in models]
            data = types.to_bytes()
            print("models", before, "->", len(types.archetypes), flush=True)
            assert len(types.archetypes) == len(models)
        elif name == f"{NAME}_chart.ytd":
            data = picture(data, gap / old, 1 - gap / old)
        (stream / name).write_bytes(data)
        tally[name.rsplit(".")[-1]] = tally.get(name.rsplit(".")[-1], 0) + 1
print(tally, flush=True)
print("hidden", santos.hide(stream, hidden), flush=True)
path = export.write_pack(NAME, stream, OUT, hidden)
shutil.move(path, OUT / "dlc.rpf")

lines[1] = lines[1].replace(f"{old / 1000:g} km", f"{SIZE / 1000:g} km")
lines[2] = f"{x0:.2f} {y1:.2f} {SIZE:.2f}"
place = lambda line: tuple(map(float, line.split()[1:3]))
lines = [line for line in lines if not line.startswith(("person ", "room ")) or inside(*place(line))]
(OUT / "rw2gta.txt").write_text("\n".join(streets(lines, inside)) + "\n", "ascii", newline="\n")
print("done", (OUT / "dlc.rpf").stat().st_size)
