
import json, collections, pathlib
from fivefury import read_ynd, read_ynv
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G = pathlib.Path(__import__("os").environ["GTA"])
c = ensure_game_crypto(); a = RpfArchive.from_path(G/"x64e.rpf", crypto=c)
C = collections.defaultdict(collections.Counter)
for e in list(a.iter_entries()):
    if e.name.lower() == "paths.rpf":
        k = a.load_nested_archive(e)
        for q in k.iter_entries():
            if not q.name.endswith(".ynd"): continue
            for n in read_ynd(k.read_entry_standalone(q)).nodes:
                if int(n.special) in (10, 14, 18): continue
                for l in n.links:
                    C["lanes"][str((l.lanes_to_other_node, l.lanes_from_other_node))] += 1
                if len(n.links) == 2 and n.dead_endness == 7:
                    C["dead2_lanes"][str(sorted((l.lanes_to_other_node, l.lanes_from_other_node) for l in n.links))] += 1
                    C["dead2_state"][int(n.state_flags)] += 1
print(json.dumps({k: v.most_common(22) for k, v in C.items()}))
