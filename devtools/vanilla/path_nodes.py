
import json, collections, pathlib, traceback
from fivefury import read_ynd
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G = pathlib.Path(__import__("os").environ["GTA"])
out = pathlib.Path(__file__).with_name("stats_ynd.json")
R = {"errors": [], "src": []}
try:
    c = ensure_game_crypto(); A = {}
    def rec(a, tag):
        for e in a.iter_entries():
            if e.name.lower().endswith(".ynd"):
                try:
                    y = read_ynd(a.read_entry_standalone(e)); A[y.area_id] = y; R["src"].append(tag)
                except Exception as x: R["errors"].append(e.name + repr(x))
        for k in a.children: rec(k, tag)
    for p in sorted(G.glob("x64*.rpf")) + [G/"common.rpf"]:
        if A: break
        a = RpfArchive.from_path(p, crypto=c)
        for e in list(a.iter_entries()):
            if e.name.lower() == "paths.rpf":
                a.load_nested_archive(e); rec(a, p.name)
    R["src"] = collections.Counter(R["src"]); R["areas"] = len(A)
    C = collections.defaultdict(collections.Counter); ex = []
    for k, y in A.items():
        for n in y.nodes:
            s = int(n.special); ped = s in (10, 14, 18)
            C["special"][s] += 1
            if ped: continue
            C["links"][len(n.links)] += 1
            if len(n.links) != 1: 
                C["dead_multi"][n.dead_endness] += 1; continue
            l = n.links[0]; t = A.get(l.area_id); m = t.nodes[l.node_id] if t and l.node_id < len(t.nodes) else None
            C["end_lanes(to,from)"][str((l.lanes_to_other_node, l.lanes_from_other_node))] += 1
            C["end_dead"][n.dead_endness] += 1; C["end_special"][s] += 1; C["end_state"][int(n.state_flags)] += 1
            C["end_shape"][int(l.shape_flags)] += 1; C["end_nav"][int(l.navigation_flags)] += 1; C["end_travel"][int(l.travel_flags)] += 1
            C["end_group"][n.group]+=1; C["end_density"][n.density]+=1
            if m:
                C["next_special"][int(m.special)] += 1; C["next_links"][len(m.links)] += 1
                b = [q for q in m.links if q.area_id == n.area_id and q.node_id == n.node_id]
                C["back"][str([(q.lanes_to_other_node, q.lanes_from_other_node, int(q.shape_flags)) for q in b])] += 1
    R["C"] = {k: v.most_common(18) for k, v in C.items()}
except Exception: R["fatal"] = traceback.format_exc()
print(json.dumps(R))
