import sys;sys.path.insert(0,__file__.rsplit('/devtools',1)[0])
from pathlib import Path
import shapely,collections,numpy as np
from rw2gta import world,ground,navmesh,pipeline,traffic
w=world.load(*map(float,sys.argv[1:4]),Path('/tmp/geo'))
w.strata=ground.plan(w,[w.extent])
print({k:round(v.area) for k,v in w.layers.items()})
print(round(traffic.cover(w,'road').area))
f,k=navmesh._faces(w,np.array((6300.,-1500,0)))
c=collections.Counter()
for g,n in zip(shapely.area(f),k): c[n]+=round(g)
print(c)
xyz,p=navmesh.polygons(w,w.surface,np.array((6300.,-1500,0)))
print(collections.Counter(n for _,n in p))
