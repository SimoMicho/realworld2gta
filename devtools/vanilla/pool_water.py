
import json, collections, pathlib, time
import fivefury
from fivefury import read_ydr, jenk_hash
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G = pathlib.Path(__import__("os").environ["GTA"])
c = ensure_game_crypto(); t=time.time(); out=[]; seen=collections.Counter(); err=[]; P=collections.defaultdict(collections.Counter); arche=collections.Counter()
def walk(a, src, depth=0):
    for e in list(a.iter_entries()):
        if time.time()-t>200: return
        n=e.name.lower()
        if n.endswith(".rpf") and depth<3 and ("ch2" in n or "ch1" in n or "bh1" in n or "ss1" in n or depth==0):
            try: walk(a.load_nested_archive(e), src+"/"+n, depth+1)
            except Exception as x: err.append(str(x)[:90])
        elif n.endswith(".ydr") and ("pool" in n or "water" in n or "wtr" in n):
            seen[src]+=1
            try: y=read_ydr(a.read_entry_standalone(e))
            except Exception as x: err.append(n+str(x)[:90]); continue
            for m in y.materials:
                sn=str(getattr(m,"shader_name",None) or getattr(m,"shader",None)); arche[sn]+=1
                if "water" in sn.lower() and len(out)<8:
                    out.append((src,n,sn,{k:str(getattr(m,k))[:500] for k in dir(m) if not k.startswith("_") and k in ("parameters","textures","render_bucket","shader_file_name","shader_file","draw_bucket")}))
for p in ["x64o.rpf","x64n.rpf"]:
    walk(RpfArchive.from_path(G/p, crypto=c), p)
print(json.dumps({"t":time.time()-t,"seen":seen.most_common(8),"shaders":arche.most_common(25),"out":out,"err":err[:5]},default=str))
