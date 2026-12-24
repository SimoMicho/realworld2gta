"""usage: python devtools/checks/tree_heights.py LAT LON SIZE [PICTURE.png]     tree heights, land cover and 30 m elevation of a place"""
import sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..'))
from pathlib import Path; import numpy as np, time
from rw2gta import world,raster
from PIL import Image,ImageDraw
import shapely
lat,lon,size=map(float,sys.argv[1:4]); c=Path('/tmp/geo')
w=world.World.around(lat,lon,size); t=time.time()
p=raster.canopy(w,c); print('canopy',None if p is None else (p.data.shape,p.data.max(),(p.data>2).mean()),time.time()-t)
q=raster.cover(w,c); print('cover',dict(zip(*[v.tolist() for v in np.unique(q.data,return_counts=True)])) if q else None,time.time()-t)
d=raster.dem30(w,c); print('dem',d and (d.data.min(),d.data.max()),time.time()-t)
if len(sys.argv)>4:
    world.load_vectors(w,c)
    n=1200; s=np.linspace(-size/2,size/2,n); X,Y=np.meshgrid(s,s[::-1])
    v=np.clip(p.value(X,Y)*10,0,255).astype('u1')
    im=Image.fromarray(np.dstack((v//3,v,v//3))); dr=ImageDraw.Draw(im); f=n/size
    at=lambda c:[((x+size/2)*f,(size/2-y)*f) for x,y in c]
    for b in w.buildings: dr.polygon(at(b.poly.exterior.coords),outline=(255,120,80))
    for r in w.roads: dr.line(at(r.line),fill=(90,90,255) if r.drivable else (60,60,120))
    im.save(sys.argv[4])
