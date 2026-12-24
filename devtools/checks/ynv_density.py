import sys,glob,collections
from fivefury import read_ynv
C=collections.defaultdict(collections.Counter)
for f in glob.glob(sys.argv[1]+'/stream/*.ynv'):
    n=read_ynv(open(f,'rb').read()); vs=[(v.x,v.y) if hasattr(v,'x') else v[:2] for v in n.vertices]
    for o in n.polys:
        f0,f1=int(o.poly_flags0),int(o.poly_flags1); k='pave' if f0&4 else 'road' if f1&1024 else 'other'
        z=[vs[g] for g in n.indices[o.index_id:o.index_id+o.index_count]]
        C[k][(f1>>14)&7]+=round(abs(sum(z[w][0]*z[(w+1)%len(z)][1]-z[(w+1)%len(z)][0]*z[w][1] for w in range(len(z))))/2,1)
for k,v in C.items(): print(k,{a:round(b) for a,b in v.items()})
