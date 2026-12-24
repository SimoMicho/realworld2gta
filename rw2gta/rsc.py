"""Resource details fivefury 0.5.1 gets wrong for the real game, checked against vanilla files.

* Texture dictionaries: fivefury lets a texture straddle two memory pages and writes a wrong row
  stride. The game loads each page separately, so requesting the dictionary crashed it. `ytd`
  packs textures so that none crosses a page.
* Drawables: shader constants must carry their register number. `fix_registers` fills it in.
"""
from __future__ import annotations

import struct
import zlib

from fivefury import jenk_hash

PAGE = 0x2000
REGISTERS = {jenk_hash("water_poolenv") & 0xFFFFFFFF: (197, 153, 152, 151, 149)}      # shaders that do not count up from 160
FOURCC = {"BC1": 0x31545844, "BC3": 0x35545844}  # DXT1, DXT5


def _pages(size: int, count: int) -> int:
    """Page flags for `count` equal pages of `size` bytes."""
    shift = (size // PAGE).bit_length() - 1
    if size != PAGE << shift or shift > 15 or count > 127:
        raise ValueError(f"cannot describe {count} pages of {size} bytes")
    return shift | count << 17


def _rsc7(version: int, system: bytes, sys_flags: int, graphics: bytes = b"", gfx_flags: int = 0) -> bytes:
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    body = z.compress(system + graphics) + z.flush()
    return struct.pack("<4sIII", b"RSC7", version, sys_flags | (version >> 4 & 15) << 28,
                       gfx_flags | (version & 15) << 28) + body


def ytd(textures: dict[str, tuple[int, int, str, list[bytes]]]) -> bytes:
    """Build a texture dictionary from {name: (width, height, "BC1"|"BC3", mip levels)}."""
    items = sorted((jenk_hash(k) & 0xFFFFFFFF, k, v) for k, v in textures.items())
    n = len(items)
    # graphics: first fit into equal pages, 16-byte aligned
    blobs = [b"".join(v[3]) for _, _, v in items]
    size = PAGE
    while size < max(map(len, blobs)) or sum(map(len, blobs)) > size * 90:
        size *= 2
    used: list[int] = []
    where = [0] * n
    for i in sorted(range(n), key=lambda i: -len(blobs[i])):
        need = (len(blobs[i]) + 15) & ~15
        for p, u in enumerate(used):
            if u + need <= size:
                break
        else:
            p, u = len(used), 0
            used.append(0)
        where[i], used[p] = p * size + u, u + need
    graphics = bytearray(size * len(used))
    for at, blob in zip(where, blobs):
        graphics[at:at + len(blob)] = blob
    # system: header, page map, hashes, pointers, texture structs, names
    align = lambda x: (x + 15) & ~15
    hashes = 0x50
    pointers = align(hashes + 4 * n)
    structs = align(pointers + 8 * n)
    names = structs + 0x90 * n
    strings, name_at = bytearray(), []
    for _, name, _ in items:
        name_at.append(names + len(strings))
        strings += name.encode() + b"\0"
    page_map = align(names + len(strings))
    total = page_map + 16 + 256 * 16  # the game fills this in, one entry per page
    sys_page = PAGE
    while sys_page < total:
        sys_page *= 2
    s = bytearray(sys_page)
    v = 0x50000000
    struct.pack_into("<IIQQIIQHHIQHHI", s, 0, 0x40573510, 1, v + page_map, 0, 1, 0, v + hashes, n, n, 0, v + pointers, n, n, 0)
    s[page_map + 8], s[page_map + 9] = 1, len(used)
    for i, (h, _, (w, height, fmt, mips)) in enumerate(items):
        struct.pack_into("<I", s, hashes + 4 * i, h)
        t = structs + 0x90 * i
        struct.pack_into("<Q", s, pointers + 8 * i, v + t)
        struct.pack_into("<II", s, t, 0x40619668, 1)
        struct.pack_into("<Q", s, t + 0x28, v + name_at[i])
        struct.pack_into("<I", s, t + 0x30, 0x00800001)
        struct.pack_into("<I", s, t + 0x40, 0x20000214)
        stride = w // 2 if fmt == "BC1" else w
        struct.pack_into("<HHHHIBBH", s, t + 0x50, w, height, 1, stride, FOURCC[fmt], 0, len(mips), 0)
        struct.pack_into("<Q", s, t + 0x70, 0x60000000 + where[i])
    s[names:names + len(strings)] = strings
    return _rsc7(13, bytes(s), _pages(sys_page, 1), bytes(graphics), _pages(size, len(used)))


def fix_registers(ydr: bytes) -> bytes:
    """Number the shader parameters of a .ydr the way the game's own files do."""
    header, raw = ydr[:16], bytearray(zlib.decompress(ydr[16:], -15))

    def ptr(at: int) -> int:
        return struct.unpack_from("<Q", raw, at)[0] & 0x0FFFFFFF

    group = ptr(0x10)
    for i in range(struct.unpack_from("<H", raw, group + 0x18)[0]):
        shader = ptr(ptr(group + 0x10) + 8 * i)
        params, count = ptr(shader), raw[shader + 0x10]
        name = struct.unpack_from("<I", raw, shader + 8)[0]
        if name in REGISTERS:
            for k, r in enumerate(REGISTERS[name]):
                raw[params + 16 * k + 1] = r
            continue
        register = 160
        for k in reversed(range(count)):
            at = params + 16 * k
            if raw[at]:
                raw[at + 1] = register & 0xFF
                register += raw[at]
            else:
                raw[at + 1] = 0 if k == 0 else k + 1
    z = zlib.compressobj(6, zlib.DEFLATED, -15)
    return header + z.compress(bytes(raw)) + z.flush()
