"""usage: GTA=<game folder> python pools.py <app folder>     how many files of each kind the game has room for (gameconfig.xml). Only reads."""
import os
import pathlib
import re
import sys

sys.path.insert(0, sys.argv[1])
from rw2gta.rpfedit import Rpf  # noqa: E402

text = Rpf(pathlib.Path(os.environ["GTA"]) / "update/update.rpf").read("common/data/gameconfig.xml").decode("utf-8", "ignore")
for name, size in re.findall(r'<PoolName>([^<]+)</PoolName>\s*<PoolSize value="(\d+)"', text):
    if re.search(r"Store|Archetype|MapData|Static|Bound|Entity|Building|Dummy|Instance|Object|Path|Nav|Streaming|Drawable|Txd", name, re.I):
        print(name, size)
