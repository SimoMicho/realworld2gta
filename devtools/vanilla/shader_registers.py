
import sys,pathlib,time,struct,zlib,collections
sys.path.insert(0,sys.argv[1])
from fivefury import jenk_hash
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G=pathlib.Path(__import__("os").environ["GTA"])
c=ensure_game_crypto(); t=time.time()
want={jenk_hash(n+x)&0xffffffff:n+x for n in ("normal","spec","water_poolenv","default","decal","normal_spec") for x in (".sps","")}
got=collections.defaultdict(collections.Counter)
def params(data):
    raw=zlib.decompress(data[16:],-15)
    ptr=lambda at: struct.unpack_from("<Q",raw,at)[0]&0x0FFFFFFF
    g=ptr(0x10)
    for i in range(struct.unpack_from("<H",raw,g+0x18)[0]):
        q=ptr(ptr(g+0x10)+8*i); p=ptr(q); n=raw[q+0x10]
        size=sum(16*raw[p+16*k] for k in range(n))
        hs=struct.unpack_from("<%dI"%n,raw,p+16*n+size)
        yield struct.unpack_from("<I",raw,q+8)[0],struct.unpack_from("<I",raw,q+0x18)[0],raw[q+0x10:q+0x30].hex(),tuple((hex(hs[k]),raw[p+16*k],raw[p+16*k+1]) for k in range(n))
def go(a,depth=0):
    k=0
    for e in list(a.iter_entries()):
        if time.time()-t>80: return
        n=e.name.lower()
        if n.endswith(".rpf") and depth<2:
            try: go(a.load_nested_archive(e),depth+1)
            except Exception: pass
        elif n.endswith(".ydr") and k<25 and not n.startswith("prop"):
            k+=1
            try:
                for a1,a2,h,ps in params(a.read_entry_standalone(e)):
                    nm=want.get(a1) or want.get(a2)
                    if nm: got[nm][(h,ps)]+=1
            except Exception: pass
for p in ["x64k.rpf","x64m.rpf","x64i.rpf"]:
    go(RpfArchive.from_path(G/p,crypto=c))
for n,v in got.items():
    print("==",n,sum(v.values()))
    regs=collections.Counter()
    for (h,ps),k in v.items(): regs[(h[:16]+".."+h[32:],ps)]+=k
    for q,k in regs.most_common(2): print(k,q)
