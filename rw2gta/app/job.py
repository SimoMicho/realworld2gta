"""One generation run. Reads the settings as JSON from stdin and reports progress as JSON lines on stdout."""
from __future__ import annotations

import dataclasses
import json
import sys
import traceback
from pathlib import Path


def main() -> None:
    job = json.loads(sys.stdin.readline())
    last = [""]

    def say(**message):
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    def progress(message, fraction=0.0):
        if message != last[0]:
            last[0] = message
            say(step=message)

    try:
        progress("Starting")
        from .. import pipeline, world
        w = world.load(job["lat"], job["lon"], job["size"], Path(job["cache"]), progress, job["place"])
        if not w.roads:
            raise ValueError("There are no roads in this area. Pick a place with streets.")
        w.options = world.QUALITY[job["quality"]]
        if not job.get("rooms", True):
            w.options = dataclasses.replace(w.options, rooms=0)
        say(done=pipeline.generate(w, Path(job["out"]), progress=progress))
    except Exception as e:
        traceback.print_exc()
        say(error=str(e) if isinstance(e, (ValueError, OSError)) else f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
