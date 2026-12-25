"""Finds GTA V Legacy on this PC and installs, checks and removes the generated map.

Only the "mods" folder, two small files next to GTA5.exe and nothing of the original game is written:
OpenIV.asi makes the game prefer files in "mods" over its own.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from . import santos
from .blocks import LARGEST
from .rpfedit import Rpf

NAME = "rw2gta"
DLCLIST = "common/data/dlclist.xml"
WATER = "data/levels/gta5/water.xml"
HEIGHTS = "data/levels/gta5/heightmap.dat"      # in common.rpf, and a newer one in update.rpf below "common"
ITEM = f"<Item>dlcpacks:/{NAME}/</Item>"
NEEDS = {"ScriptHookV.dll": "ScriptHookV by Alexander Blade (dev-c.com)",
         "dinput8.dll": "the ASI Loader (OpenIV > Tools > ASI Manager)",
         "OpenIV.asi": "OpenIV.ASI (OpenIV > Tools > ASI Manager)"}


def _registry(path: str, value: str) -> str | None:
    import winreg
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(root, path) as key:
                return winreg.QueryValueEx(key, value)[0]
        except OSError:
            continue
    return None


def is_game(folder) -> bool:
    return bool(folder) and (Path(folder) / "GTA5.exe").exists() and (Path(folder) / "update/update.rpf").exists()


def find_game() -> Path | None:
    """Steam libraries first, then the folders the Rockstar and Epic versions register."""
    found = []
    steam = _registry(r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath") or _registry(r"SOFTWARE\Valve\Steam", "SteamPath")
    if steam:
        lib = Path(steam) / "steamapps/libraryfolders.vdf"
        text = lib.read_text("utf-8", "ignore") if lib.exists() else ""
        for folder in [steam, *(p.replace("\\\\", "\\") for p in re.findall(r'"path"\s+"([^"]+)"', text))]:
            found.append(Path(folder) / "steamapps/common/Grand Theft Auto V")
    for value in ("InstallFolder", "InstallFolderSteam", "InstallFolderEpic"):
        folder = _registry(r"SOFTWARE\WOW6432Node\Rockstar Games\Grand Theft Auto V", value)
        if folder:
            found.append(Path(re.sub(r"\\GTAV$", "", folder)))
    return next((p for p in found if is_game(p)), None)


def running() -> bool:
    out = subprocess.run(["tasklist", "/fi", "imagename eq GTA5.exe", "/nh"], capture_output=True, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    return "GTA5.exe" in out


def status(game: Path) -> dict:
    """What is missing, whether a map is installed, and whether a game update outdated the copy in "mods"."""
    archive, original = game / "mods/update/update.rpf", game / "update/update.rpf"
    text = Rpf(archive).read(DLCLIST).decode("utf-8", "ignore") if archive.exists() else ""
    return {"missing": [{"file": f, "what": what} for f, what in NEEDS.items() if not (game / f).exists()],
            "installed": ITEM.lower() in text.lower() and (game / f"mods/update/x64/dlcpacks/{NAME}/dlc.rpf").exists(),
            "outdated": archive.exists() and original.stat().st_mtime > archive.stat().st_mtime}


def _copy(src: Path, dst: Path, progress, message: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part, size, done = dst.with_name(dst.name + ".part"), src.stat().st_size, 0
    if shutil.disk_usage(dst.parent).free < size + (1 << 28):
        raise OSError(f"Not enough free disk space for {dst.name} ({size / 1e9:.1f} GB)")
    with open(src, "rb") as a, open(part, "wb") as b:
        while block := a.read(8 << 20):
            b.write(block)
            done += len(block)
            progress(message, done / size)
    part.replace(dst)


def _register(game: Path, on: bool, progress=lambda *_: None) -> None:
    archive = game / "mods/update/update.rpf"
    if not archive.exists():
        if not on:
            return
        _copy(game / "update/update.rpf", archive, progress, "Copying update.rpf into the mods folder (once)")
    rpf = Rpf(archive)
    text = rpf.read(DLCLIST).decode("utf-8")
    listed = ITEM.lower() in text.lower()
    if on and not listed:
        text = re.sub(r"(\s*)</Paths>", lambda m: f"\n\t\t{ITEM}{m[0]}", text, count=1)
    elif not on and listed:
        text = re.sub(rf"\r?\n?[ \t]*{re.escape(ITEM)}", "", text, flags=re.I)
    else:
        return
    rpf.replace(DLCLIST, text.encode("utf-8"))


def _water(game: Path, on: bool, progress=lambda *_: None, info: dict | None = None) -> None:
    """Sea instead of the game's lakes while a map lies in the place of Los Santos. The list of water is in common.rpf: a copy in "mods"
    gets the new one. Beside it lies what is needed to undo this: nothing but a note if the copy is ours, else the list it held before."""
    archive = game / "mods/common.rpf"
    ours, before = game / "mods/common.rpf is from RealWorld2GTA.txt", game / "mods/water before RealWorld2GTA.xml"
    if ours.exists():                                        # always from the present game, never from an outdated copy
        archive.unlink(missing_ok=True)
        ours.unlink()
    elif before.exists():
        if archive.exists():
            Rpf(archive).replace(WATER, before.read_bytes())
        before.unlink()
    if not on:
        return
    if archive.exists():
        before.write_bytes(Rpf(archive).read(WATER))
    else:
        archive.parent.mkdir(parents=True, exist_ok=True)
        ours.write_text("RealWorld2GTA made the copy of common.rpf and deletes it with its map.", "ascii")
        _copy(game / "common.rpf", archive, progress, "Copying common.rpf into the mods folder")
    rpf = Rpf(archive)
    rpf.replace(WATER, santos.water(rpf.read(WATER).decode("utf-8-sig")).encode("utf-8"))
    if ours.exists() and HEIGHTS in rpf.files():
        rpf.replace(HEIGHTS, santos.heights(rpf.read(HEIGHTS), info or {}))


def _heights(game: Path, info: dict | None) -> None:
    """The heights of the map instead of the hills of Los Santos, see `santos.heights`. `None` brings back what was there before."""
    archive, before = game / "mods/update/update.rpf", game / "mods/heightmap before RealWorld2GTA.dat"
    if not archive.exists():
        before.unlink(missing_ok=True)
        return
    rpf, path = Rpf(archive), "common/" + HEIGHTS
    if before.exists():
        if path in rpf.files():
            rpf.replace(path, before.read_bytes())
        before.unlink()
    if info is not None and path in rpf.files():
        old = rpf.read(path)
        new = santos.heights(old, info)                      # first, so that a file of unknown form stops nothing halfway
        before.write_bytes(old)
        rpf.replace(path, new)


def plugin_text(pack: Path, info: dict) -> str:
    """What the plugin in the game reads: where the map lies, its name, its picture, settings and streets."""
    x, y, z = info["spawn"]
    place = (info.get("place") or "the generated map").encode("ascii", "ignore").decode()
    text = f"{x:.3f} {y:.3f} {z:.3f} 0\n{place}\n"
    if "chart" in info:
        text += " ".join(f"{v:.2f}" for v in info["chart"]) + "\n" + "".join(line + "\n" for line in info.get("plugin", ()))
        streets = pack.parents[2] / "streets.txt" if len(pack.parents) > 2 else pack
        text += streets.read_text("ascii") if streets.name == "streets.txt" and streets.exists() else ""      # older maps have none
    return text


def install(game: Path, pack: Path, info: dict, progress=lambda *_: None) -> None:
    if running():
        raise RuntimeError("GTA V is running. Close the game first.")
    if max(info.get("size_m", [0])) > LARGEST:
        raise RuntimeError(f"This map is too large for the game, which would stop while loading. Generate it again with {LARGEST / 1000:g} km or less.")
    _copy(pack, game / f"mods/update/x64/dlcpacks/{NAME}/dlc.rpf", progress, "Copying the map")
    _register(game, True, progress)
    _water(game, bool(info.get("alone")), progress, info)
    _heights(game, info if info.get("alone") else None)
    shutil.copyfile(Path(__file__).parent / "assets/rw2gta.asi", game / "rw2gta.asi")
    (game / "rw2gta.txt").write_text(plugin_text(pack, info), "ascii", newline="\n")
    progress("Installed", 1.0)


def uninstall(game: Path) -> None:
    if running():
        raise RuntimeError("GTA V is running. Close the game first.")
    _register(game, False)
    _water(game, False)
    _heights(game, None)
    for f in (f"mods/update/x64/dlcpacks/{NAME}/dlc.rpf", "rw2gta.asi", "rw2gta.txt"):
        (game / f).unlink(missing_ok=True)
