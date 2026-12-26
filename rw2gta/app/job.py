"""One generation run. Reads the settings as JSON from stdin and reports progress as JSON lines on stdout."""
from __future__ import annotations

import dataclasses
import json
import sys
import traceback
from pathlib import Path


def main() -> None:
    job = json.loads(sys.stdin.readline())
    print(json.dumps({k: v for k, v in job.items() if k not in ("cache", "out")}), file=sys.stderr, flush=True)      # to repeat a run that failed
    last = [""]

    def say(**message):
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    def progress(message, fraction=0.0):
        if message != last[0]:
            last[0] = message
            say(step=message)
        if message.startswith("Building the map in"):
            say(share=round(fraction, 3))

    try:
        progress("Starting")
        from .. import pipeline, world
        options = world.QUALITY[job["quality"]]
        if not job.get("rooms", True):
            options = dataclasses.replace(options, rooms=0)
        if job.get("winter"):
            options = dataclasses.replace(options, season="winter")
        world.World.options = options                        # loading asks for the season already
        w = world.load(job["lat"], job["lon"], job["size"], Path(job["cache"]), progress, job["place"])
        say(done=pipeline.generate(w, Path(job["out"]), progress=progress))
    except Exception as e:
        traceback.print_exc()
        say(error=str(e) if isinstance(e, (ValueError, OSError)) else f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
