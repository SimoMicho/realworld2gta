
import sys,json,collections,pathlib,time,struct,zlib
sys.path.insert(0,sys.argv[1])
import numpy as np
from fivefury import jenk_hash
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
G=pathlib.Path(__import__("os").environ["GTA"])
c=ensure_game_crypto();t=time.time()
names={};ST=collections.defaultdict(list);shown=[0];err=[];fn=collections.Counter()
from fivefury.meta.defs import meta_name
H=lambda s:(meta_name(s) if s.startswith('rage__') else jenk_hash(s))&0xffffffff
IN=H("rage__fwGrassInstanceListDef__InstanceData");LI=H("rage__fwGrassInstanceListDef");MD=H("CMapData")
def raw(b):
    if b[:4]==b"RSC7": b=b[16:]
    try: return zlib.decompress(b,-15)
    except zlib.error: return b
def SYS(b):
    f=struct.unpack_from('<I',b,8)[0]; s=0x2000<<(f&15)
    return s*(((f>>27)&1)*1//16 if 0 else 0) or sum(((f>>a)&m)*k for a,m,k in ())  or size(f)
def size(f):
    b=0x200<<((f&15)+4); return int(b*(((f>>4)&1)*16+((f>>5)&3)*8+((f>>7)&15)*4+((f>>11)&63)*2+((f>>17)&127)*1+((f>>24)&1)*0.5+((f>>25)&1)*0.25+((f>>26)&1)*0.125+((f>>27)&1)*0.0625))
def ymap(n,b):
    r=raw(b); k=struct.unpack_from("<HHH",r,0x48); p=struct.unpack_from("<Q",r,0x30)[0]&0xfffffff
    bl=[struct.unpack_from("<IIQ",r,p+16*i) for i in range(k[2])]
    if 0: shown[0]+=1; print(n,len(b),b[:8].hex(),len(r),k,[(hex(x[0]),x[1],hex(x[2])) for x in bl][:12],hex(LI),hex(IN))
    if not any(x[0]==LI for x in bl): return
    SV=SYS(b); P=lambda q:(bl[(q&0xfff)-1][2]&0xfffffff)+(q>>12)+(SV if bl[(q&0xfff)-1][2]>>28==6 else 0)
    if shown[0]<0:
        shown[0]+=1; print(json.dumps({"file":n,"size":len(r),"blocks":[(hex(x[0]),x[1],x[2]&0xfffffff) for x in bl][:14],"root":struct.unpack_from("<I",r,0x1c)[0]}))
    for x in bl:
        if x[0]!=LI: continue
        for o in range(x[2]&0xfffffff,(x[2]&0xfffffff)+x[1],96):
            box=struct.unpack_from("<8f",r,o); sc=struct.unpack_from("<4f",r,o+32); a,lod=struct.unpack_from("<II",r,o+48); f=struct.unpack_from("<3f",r,o+56)
            q,n1,n2=struct.unpack_from("<QHH",r,o+72)
            at=P(q&0xffffffff); I=np.frombuffer(r,dtype=[("p","<u2",3),("n","u1",2),("c","u1",3),("s","u1"),("ao","u1"),("pad","u1",3)],count=n1,offset=at)
            A=(box[4]-box[0])*(box[5]-box[1])
            xy=(I["p"][:,:2]*(np.array([box[4]-box[0],box[5]-box[1]])/65535)//2).astype(int)
            occ=len(np.unique(xy,axis=0))*4
            ST[a].append((n1,A,occ,box[6]-box[2],lod,sc[:3],f,I["n"].mean(0).tolist(),I["c"].mean(0).tolist(),I["c"].std(0).tolist(),float(I["s"].mean()),float(I["ao"].mean()),I["pad"].max(0).tolist(),struct.unpack_from("<I",r,o+68)[0],n,q>>32,n2,box[3],box[7],box[:3]))
def walk(a,src,depth=0):
    for e in list(a.iter_entries()):
        if time.time()-t>150: return
        n=e.name.lower()
        if n.endswith((".ydr",".ydd")): names[H(n[:-4])]=n[:-4]
        if n.endswith(".rpf") and depth<3:
            if ".rpf" in n and any(k in n for k in ("inst","veg","proc","prop","lev_des","metadata","meta","v_")) or depth==0 and not any(k in n for k in ("ped","vehic","weap","cloth","interior","cuts","anim")):
                try: walk(a.load_nested_archive(e),src+"/"+n,depth+1)
                except Exception as x: err.append(n+str(x)[:60])
        elif n.endswith(".ymap") and "grass" in n and len(ST)<60:
            fn[src]+=1
            if fn[src]>25: continue
            try: ymap(n,a.read_entry_standalone(e))
            except Exception as x: err.append(n+repr(x)[:80])
for p in ["x64c.rpf","x64i.rpf","x64l.rpf","x64k.rpf","x64m.rpf","x64j.rpf"]:
    if (G/p).exists():
        try: walk(RpfArchive.from_path(G/p,crypto=c),p)
        except Exception as x: err.append(p+repr(x)[:80])
print("t",round(time.time()-t),dict(fn)); print("ERR",err[:4],len(err))
for a,v in sorted(ST.items(),key=lambda q:-sum(x[0] for x in q[1])):
    n=sum(x[0] for x in v)
    print(names.get(a,a),"batches",len(v),"inst",n,"per m2 bbox %.2f occ2m %.2f"%(n/sum(x[1] for x in v),n/sum(x[2] for x in v)),"boxA",round(np.median([x[1] for x in v])),"maxn",max(x[0] for x in v))
    w=np.array([x[0] for x in v]); av=lambda i:(np.array([x[i] for x in v],float).T@w/w.sum()).round(1).tolist(); print("    lod",collections.Counter((x[4],round(x[6][0])) for x in v).most_common(2),"sc",[round(q,2) for q in v[0][5]],"normal",av(7),"col",av(8),"std",av(9),"scale",av(10),"ao",av(11),"pad",v[0][12],"in",sorted({x[14][:4] for x in v})[:12])

