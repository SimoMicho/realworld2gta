"""Change one small file inside a huge RPF7 archive without rewriting the archive."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

from fivefury.crypto import ensure_game_crypto

OPEN = 0x4E45504F       # plain table of contents, what the OpenIV.asi loader accepts for files in "mods"
SECTOR = 512


class Rpf:
    """Table of contents of an archive. Only reads until `replace` is called."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            magic, self.count, self.names_len, self.encryption = struct.unpack("<4s3I", f.read(16))
            if magic != b"7FPR" or self.names_len >> 28:
                raise ValueError(f"{self.path.name} is not a PC RPF7 archive")
            toc, names = f.read(self.count * 16), f.read(self.names_len)
        plain = lambda b: ensure_game_crypto().decrypt_archive_table(
            b, self.encryption, archive_name=self.path.name, archive_size=self.path.stat().st_size)
        self.toc, self.names = bytearray(plain(toc)), plain(names)

    def _entry(self, i):
        low, a, b = struct.unpack_from("<QII", self.toc, i * 16)
        start = low & 0xFFFF
        return self.names[start:self.names.index(b"\0", start)].decode().lower(), low, a, b

    def find(self, path: str) -> int:
        """Index of a file, given its path with forward slashes."""
        at = 0
        for part in path.lower().split("/"):
            _, low, first, n = self._entry(at)
            if low >> 32 != 0x7FFFFF00:
                raise KeyError(path)
            at = next((i for i in range(first, first + n) if self._entry(i)[0] == part), None)
            if at is None:
                raise KeyError(path)
        return at

    def files(self, at: int = 0, where: str = "") -> set[str]:
        """Paths of all files, in small letters."""
        _, _, first, n = self._entry(at)
        out = set()
        for i in range(first, first + n):
            name, low, _, _ = self._entry(i)
            out |= self.files(i, f"{where}{name}/") if low >> 32 == 0x7FFFFF00 else {where + name}
        return out

    def read(self, path: str) -> bytes:
        name, low, size, encrypted = self._entry(self.find(path))
        stored = low >> 16 & 0xFFFFFF
        with open(self.path, "rb") as f:
            f.seek((low >> 40 & 0x7FFFFF) * SECTOR)
            data = f.read(stored or size)
        if encrypted:
            enc = self.encryption if self.encryption != OPEN else 0x0FEFFFFF
            data = ensure_game_crypto().decrypt_entry_payload(data, enc, entry_name=name, entry_length=size)
        return zlib.decompress(data, -15) if stored else data

    def replace(self, path: str, data: bytes) -> None:
        """Append the new content, then switch the table over in one write."""
        i = self.find(path)
        _, low, _, _ = self._entry(i)
        z = zlib.compressobj(9, zlib.DEFLATED, -15)
        packed = z.compress(data) + z.flush()
        with open(self.path, "r+b") as f:
            end = -(-f.seek(0, 2) // SECTOR) * SECTOR
            f.seek(end)
            f.write(packed + bytes(-len(packed) % SECTOR))
            f.flush()
            struct.pack_into("<QII", self.toc, i * 16,
                             low & 0xFFFF | len(packed) << 16 | end // SECTOR << 40, len(data), 0)
            f.seek(0)
            f.write(struct.pack("<4s3I", b"7FPR", self.count, self.names_len, OPEN) + self.toc + self.names)
        self.encryption = OPEN
