"""Everything that makes the map alive: traffic paths, navigation mesh, vegetation, street furniture."""
from __future__ import annotations


def build(w, tiles, name: str, progress=lambda *_: None) -> dict[str, bytes]:
    """Return extra files for the pack, by file name (.ynd, .ynv, .ymap). Positions are GTA coordinates."""
    return {}
