"""usage: python devtools/generate.py LAT LON SIZE_M OUT_DIR [CACHE_DIR]     run the whole pipeline from the command line"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rw2gta import game, pipeline, world  # noqa: E402

lat, lon, size = map(float, sys.argv[1:4])
start, last = time.time(), None


def progress(message, _fraction):
    global last
    if message != last:
        print(f"{time.time() - start:6.1f}s {message}", flush=True)
        last = message


w = world.load(lat, lon, size, Path(sys.argv[5] if len(sys.argv) > 5 else "cache"), progress)
out = Path(sys.argv[4])
info = pipeline.generate(w, out, progress=progress)
(out / "rw2gta.txt").write_text(game.plugin_text(out / info["pack"], info), "ascii", newline="\n")      # ready to copy into the game
print(info)
