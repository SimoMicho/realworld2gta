import sys,pickle;sys.path.insert(0,__file__.rsplit('/devtools',1)[0])
from pathlib import Path
import numpy as np,shapely,collections
from rw2gta import world,terrain,ground,bridges
import json
m=dict(zip(('lat','lon'),map(float,sys.argv[1:3])));m['size_m']=[float(sys.argv[3])]
w=world.load(m['lat'],m['lon'],m['size_m'][0],Path('/tmp/geo'))
s=ground.plan(w,[w.extent])
print('water',w.water.area,'lakes',len(w.lakes))
print('--deck ends')
for d in s.decks:
    r=d.road; L=r.line
    for e,(p,q) in enumerate(((L[0],L[min(1,len(L)-1)]),(L[-1],L[-2]))):
        o=p+(p-q)/max(np.hypot(*(p-q)),1e-6)*1.0
        if abs(o[0])>w.half_w-1 or abs(o[1])>w.half_h-1: continue
        g=float(s.z(*o)); z=float(r.z[0 if e==0 else -1])
        if abs(g-z)>.35 and not any(k is not d and k.outline.contains(shapely.Point(o)) for k in s.decks): print(r.cls,r.subclass,'drv',r.drivable,'w',r.width,'len',round(d.line.length),'end',np.round(p),'deck',round(z,2),'ground',round(g,2))
print('--coast heights')
b=[]
for g in shapely.get_parts(w.water):
    q=shapely.get_coordinates(shapely.segmentize(g.buffer(.3).boundary,3)); b.append(q)
if b:
    q=np.concatenate(b); k=shapely.contains_xy(w.extent.buffer(-2),*q.T)&~shapely.contains_xy(w.water,*q.T); q=q[k]
    h=s.z(*q.T); print(np.round(np.percentile(h,[0,1,5,25,50,75,100]),2))
print('--buildings near water')
for x in []:
    if w.water.distance(x.poly)<2: print(x.kind,getattr(x,'cls',''),x.name[:30],'h',x.height,'a',round(x.poly.area),np.round(shapely.get_coordinates(x.poly.centroid)[0]))
print('--tiny')
for x in []:
    if x.poly.area<30: print(x.kind,x.name[:30],'h',x.height,x.floors,'a',round(x.poly.area),np.round(shapely.get_coordinates(x.poly.centroid)[0]),x.min_height)
gy,gx=np.gradient(w.land,w.dem_step); sl=np.hypot(gx,gy)
X,Y=w.grid_points(); far=shapely.distance(s.roadway,shapely.points(X.ravel(),Y.ravel())).reshape(X.shape); near=shapely.STRtree([x.poly for x in w.buildings]).query_nearest(shapely.points(X.ravel(),Y.ravel()),return_distance=True,all_matches=False)[1].reshape(X.shape)
k=(far>3)&(near>0)&(near<10)&~shapely.contains_xy(w.water.buffer(3),X,Y)
cur=np.abs(4*w.land-np.roll(w.land,1,0)-np.roll(w.land,-1,0)-np.roll(w.land,1,1)-np.roll(w.land,-1,1))
print('slope pct >.15 >.3',np.mean(sl[k]>.15),np.mean(sl[k]>.3),'bend',np.percentile(cur[k],[50,90,99]).round(3))
print('--worst')
q=sl*k
for _ in range(14):
    i=np.unravel_index(np.argmax(q),q.shape); x,y=X[i],Y[i]
    print(round(x),round(y),'slope',round(sl[i],2),'near',round(near[i],1),'road',round(far[i],1),'z',np.round(w.land[i[0]-2:i[0]+3,i[1]-2:i[1]+3],1).tolist(), 'dem',round(float(w.city[0][i]) if w.city else 0,1))
    q[np.hypot(X-x,Y-y)<25]=0
