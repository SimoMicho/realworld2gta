
import json, collections, pathlib, re, time
from fivefury import read_ynv
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G = pathlib.Path(__import__("os").environ["GTA"])
c = ensure_game_crypto(); C = collections.defaultdict(collections.Counter); src=[]; t=time.time()
# areas in the game: suburb = Vinewood/Rockford hills, mirror park; downtown; 
AREAS={"mirror_park":(900,-800,1300,-400),"rockford":(-1000,100,-500,500),"downtown":(-100,-900,300,-500),"south_ls":(0,-2000,400,-1600),"desert_town":(1700,3600,2000,3900)}
def area(q):
    n=len(q); return abs(sum(q[i].x*q[(i+1)%n].y-q[(i+1)%n].x*q[i].y for i in range(n)))/2
for p in sorted(G.glob("x64*.rpf")):
    if src: break
    r = RpfArchive.from_path(p, crypto=c)
    for e in list(r.iter_entries()):
        if "navmesh" in e.name.lower() and e.name.lower().endswith(".rpf"):
            k = r.load_nested_archive(e); src.append(p.name+"/"+e.name)
            for q in k.iter_entries():
                m = re.match(r"navmesh\[(\d+)\]\[(\d+)\]\.ynv", q.name.lower())
                if not m: continue
                x, y = (int(v)*50-6000+75 for v in m.groups())
                for name,(x0,y0,x1,y1) in AREAS.items():
                    if x0<=x<=x1 and y0<=y<=y1:
                        n = read_ynv(k.read_entry_standalone(q))
                        vs=[(float(v.x),float(v.y)) if hasattr(v,"x") else (float(v[0]),float(v[1])) for v in n.vertices]
                        for o in n.polys:
                            f0,f1=int(o.poly_flags0),int(o.poly_flags1)
                            kind="pave" if f0&4 else "road" if f1&1024 else "other"
                            z=[vs[g] for g in n.indices[o.index_id:o.index_id+o.index_count]]
                            z=sum(z[w][0]*z[(w+1)%len(z)][1]-z[(w+1)%len(z)][0]*z[w][1] for w in range(len(z)))/2
                            C[name+":"+kind][(f1>>14)&7]+=round(abs(z),1)
                            C[name+":spawn"][kind+str((f1>>9)&1)]+=1
                            if kind=="pave":
                                for e2 in n.edges[o.index_id:o.index_id+o.index_count]:
                                    C["pave_edge_space"][str((e2.poly1.space_around_vertex,e2.poly1.space_beyond_edge))]+=1
print(json.dumps({"src":src,"t":time.time()-t,"C":{k:{str(a):b for a,b in v.most_common(9)} for k,v in C.items()}}))
