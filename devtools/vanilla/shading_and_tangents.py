
import sys,pathlib,time,collections
sys.path.insert(0,sys.argv[1])
import numpy as np
from fivefury.rpf.archive import RpfArchive
from fivefury.crypto import ensure_game_crypto
from fivefury.ydr.reader import read_ydr
G=pathlib.Path(__import__("os").environ["GTA"])
c=ensure_game_crypto(); t=time.time(); H=collections.Counter(); P=collections.defaultdict(list); C=collections.defaultdict(list); SH=collections.Counter(); seen=0; err=collections.Counter(); shown=0
def go(a,depth=0):
    global seen,shown
    k=0
    for e in list(a.iter_entries()):
        if time.time()-t>45: return
        n=e.name.lower()
        if n.endswith(".rpf") and depth<2:
            try: go(a.load_nested_archive(e),depth+1)
            except Exception as x: err[repr(x)[:60]]+=1
        elif n.endswith(".ydr") and k<12 and not n.startswith(("prop","v_")):
            k+=1
            try: y=read_ydr(a.read_entry_standalone(e))
            except Exception as x: err[repr(x)[:60]]+=1; continue
            seen+=1
            for m in y.materials:
                SH[m.shader_file_name]+=1
                for p in m.parameters:
                    if not p.is_texture and p.name in("bumpiness","specularIntensityMult","specularFalloffMult","specularFresnel","specMapIntMask","HardAlphaBlend"): P[(m.shader_file_name,p.name)].append(str(p.value))
            if not shown: shown=1; print([q for q in dir(y) if not q.startswith("_")]); 
            ms=getattr(y,"meshes",None) or []
            for g in ms:
                if shown==1: shown=2; print([q for q in dir(g) if not q.startswith("_")])
                try:
                    T=g.tangents; 
                    mat=y.materials[g.material_index].shader_file_name if hasattr(g,"material_index") else ""
                    col=g.colours0
                    if col: 
                        cc=np.array([tuple(q) for q in col],float); C[mat].append(np.concatenate((np.percentile(cc,5,0),cc.mean(0))))
                    if not T: continue
                    pos=np.array([tuple(q) for q in g.positions]); uv=np.array([tuple(q) for q in g.texcoords[0]]); nr=np.array([tuple(q) for q in g.normals]); T=np.array([tuple(q) for q in T]); I=np.array(g.indices).reshape(-1,3)[:60]
                    for i in I:
                        d1,d2=pos[i[1]]-pos[i[0]],pos[i[2]]-pos[i[0]]; a1,a2=uv[i[1]]-uv[i[0]],uv[i[2]]-uv[i[0]]; det=a1[0]*a2[1]-a2[0]*a1[1]
                        if abs(det)<1e-9: continue
                        Tu=(d1*a2[1]-d2*a1[1])/det; Bv=(d2*a1[0]-d1*a2[0])/det; q=T[i[0]]
                        H[(mat,"T.dPdu>0",bool(q[:3]@Tu>0),"B.dPdv>0",bool(np.cross(nr[i[0]],q[:3])*q[3]@Bv>0))]+=1
                except Exception as x: err[repr(x)[:90]]+=1
for p in ["x64k.rpf","x64m.rpf","x64i.rpf"]:
    if time.time()-t<35: go(RpfArchive.from_path(G/p,crypto=c))
print(seen,err.most_common(4)); print(SH.most_common(25))
for k,v in C.items(): print("COL",k,len(v),np.mean(v,0).round(2).tolist())

from fivefury import read_ytd
def dec(b,w,h):
    a=np.frombuffer(b,np.uint8)[:w*h//2].reshape(-1,8); c0=a[:,0]|a[:,1].astype(int)<<8; c1=a[:,2]|a[:,3].astype(int)<<8
    R=lambda q:np.stack(((q>>11)*255/31,((q>>5)&63)*255/63,(q&31)*255/31),-1)
    p0,p1=R(c0),R(c1); pal=np.stack((p0,p1,(2*p0+p1)/3,(p0+2*p1)/3),1); ix=a[:,4]|a[:,5].astype(np.int64)<<8|a[:,6].astype(np.int64)<<16|a[:,7].astype(np.int64)<<24
    px=np.stack([pal[np.arange(len(a)),(ix>>(2*i))&3] for i in range(16)],1).reshape(h//4,w//4,4,4,3)
    return px.transpose(0,2,1,3,4).reshape(h,w,3)
res=[];first=1
def go2(a,depth=0):
    global first
    for e in list(a.iter_entries()):
        if len(res)>=25 or time.time()-t>95: return
        n=e.name.lower()
        if n.endswith(".rpf") and depth<2:
            try: go2(a.load_nested_archive(e),depth+1)
            except Exception as x: pass
        elif n.endswith(".ytd"):
            try: y=read_ytd(a.read_entry_standalone(e))
            except Exception as x: continue
            for q in getattr(y,"textures",[])[:60]:
                if first: first=0; print([z for z in dir(q) if not z.startswith("_")])
                nm=str(q.name).lower()
                if nm.endswith(("_n","_nm","_nrm","_normal")) and len(res)<25:
                    try:
                        f=str(q.format); 
                        if "BC1" not in f and "DXT1" not in f: continue
                        w,h=q.width,q.height; raw=q.data if hasattr(q,"data") else q.mipmaps[0]
                        I=dec(bytes(raw),w,h); X=I[...,0]-127.5;Y=I[...,1]-127.5
                        dx=np.roll(X,-1,0)-np.roll(X,1,0); dy=np.roll(Y,-1,1)-np.roll(Y,1,1)
                        res.append((nm,w,h,I.reshape(-1,3).mean(0).round().tolist(),round(float(np.corrcoef(dx.ravel(),dy.ravel())[0,1]),2)))
                    except Exception as x: res.append((nm,repr(x)[:60]))
go2(RpfArchive.from_path(G/"x64k.rpf",crypto=c)); print(res)
