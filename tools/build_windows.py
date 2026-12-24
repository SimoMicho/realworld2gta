"""Builds the portable Windows app on Linux: python tools/build_windows.py OUT_DIR

The result is OUT_DIR/RealWorld2GTA with its own Python (official NuGet package) and the pinned Windows wheels, and a ZIP
of it. Needs pip, clang and lld.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "3.13.9"
KEEP_OUT = ("tests", "test", "__pycache__", "include", "f2py")


def unpack(data, target: Path, prefix: str = "") -> None:
    with zipfile.ZipFile(data) as z:
        for name in z.namelist():
            inner = name.removeprefix(prefix)
            if name.startswith(prefix) and inner and not name.endswith("/") and not set(inner.split("/")) & set(KEEP_OUT):
                (target / inner).parent.mkdir(parents=True, exist_ok=True)
                (target / inner).write_bytes(z.read(name))


def launcher(out: Path) -> None:
    llvm = Path(shutil.which("clang")).resolve().parent
    with tempfile.TemporaryDirectory() as t:
        libs = {"KERNEL32": "GetModuleFileNameW\nCreateProcessW\nExitProcess", "USER32": "MessageBoxW"}
        for lib, names in libs.items():
            Path(t, lib + ".def").write_text(f"LIBRARY {lib}.dll\nEXPORTS\n{names}\n")
            subprocess.run([llvm / "llvm-dlltool", "-m", "i386:x86-64", "-d", f"{t}/{lib}.def", "-l", f"{t}/{lib}.lib"], check=True)
        subprocess.run(["clang++", "--target=x86_64-pc-windows-msvc", "-O1", "-ffreestanding", "-fno-exceptions", "-fno-rtti",
                        "-mno-stack-arg-probe", "-fno-stack-protector", "-c", ROOT / "plugin/launcher.cpp", "-o", f"{t}/a.obj"], check=True)
        subprocess.run(["lld-link", "/nodefaultlib", "/subsystem:windows", "/entry:start", f"/out:{out}", f"{t}/a.obj",
                        *(f"{t}/{lib}.lib" for lib in libs)], check=True)


def main() -> None:
    out = Path(sys.argv[1]).resolve() / "RealWorld2GTA"
    if out.exists():
        shutil.rmtree(out)
    site = out / "python/Lib/site-packages"
    with urllib.request.urlopen(f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/python.{PYTHON}.nupkg") as r:
        unpack(io.BytesIO(r.read()), out / "python", "tools/")
    for extra in ("Lib/site-packages", "Lib/ensurepip", "Lib/idlelib", "Lib/venv", "libs", "Scripts"):
        shutil.rmtree(out / "python" / extra, ignore_errors=True)
    with tempfile.TemporaryDirectory() as wheels:
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "--platform", "win_amd64",
                        "--python-version", PYTHON, "-d", wheels, "-r", ROOT / "requirements.txt"], check=True)
        for wheel in Path(wheels).glob("*.whl"):
            unpack(wheel, site)
    shutil.copytree(ROOT / "rw2gta", out / "rw2gta", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("README.md", "LICENSES.md"):
        shutil.copy(ROOT / name, out)
    launcher(out / "RealWorld2GTA.exe")
    shutil.make_archive(str(out), "zip", out.parent, out.name)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {size / 1e6:.0f} MB, ZIP {out.with_suffix('.zip').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
