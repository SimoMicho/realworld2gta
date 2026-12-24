
import sys,pathlib,time,struct,re
sys.path.insert(0,sys.argv[1])
from fivefury import jenk_hash
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G=pathlib.Path(__import__("os").environ["GTA"])
c=ensure_game_crypto();t=time.time()
names=["urbangrngrass_01","urbandrygrass_01","urbangrnfrnds_01","urbanweeds01","proc_grasses01","proc_grassdandelion01","prop_bench_01a"]
hs={n:struct.pack("<I",jenk_hash(n)&0xffffffff) for n in names}
import zlib
def raw(b):
    if b[:4]==b"RSC7": b=b[16:]
    try: return zlib.decompress(b,-15)
    except zlib.error: return b
def walk(a,src,depth=0):
    for e in list(a.iter_entries()):
        if time.time()-t>100: return
        n=e.name.lower()
        if n.rsplit(".",1)[0] in names: print("MODEL",src,n)
        if n.endswith(".rpf") and depth<3 and not any(k in n for k in ("ped","vehic","weap","cloth","cuts","anim","audio")):
            try: walk(a.load_nested_archive(e),src+"/"+n,depth+1)
            except Exception as x: pass
        elif n.endswith(".ytyp"):
            try:
                r=raw(a.read_entry_standalone(e)); hit=[k for k,h in hs.items() if h in r]
                if hit: print("YTYP",src,n,hit)
            except Exception as x: print("e",n,repr(x)[:60])
        elif n in ("gta5.meta","def_perm.ityp","_manifest.ymf") and n!="_manifest.ymf" or n in("images.meta","common.rpf"): print("F",src,n)
for p in ["x64c.rpf","x64a.rpf","x64i.rpf","x64g.rpf","x64h.rpf"]:
    if (G/p).exists():
        try: walk(RpfArchive.from_path(G/p,crypto=c),p)
        except Exception as x: print(p,repr(x)[:80])
a=RpfArchive.from_path(G/"common.rpf",crypto=c)
for e in a.iter_entries():
    if e.name.lower() in ("gta5.dat","images.meta","gta5.meta"):
        b=a.read_entry_standalone(e); b=b if isinstance(b,bytes) else bytes(b); x=b.decode("latin1"); print(e.name,len(x)); print([l.strip() for l in x.splitlines() if re.search("ityp|proc|ytyp",l,re.I)][:40])
print(round(time.time()-t))
