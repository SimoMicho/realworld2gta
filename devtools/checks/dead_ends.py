import glob,collections
from fivefury import read_ynd
import sys
for d in sys.argv[1:]:
    A={}
    for f in glob.glob(d+'/stream/nodes*.ynd'):
        y=read_ynd(open(f,'rb').read()); A[y.area_id]=y
    c=collections.Counter()
    for y in A.values():
        for n in y.nodes:
            if int(n.special)==10 or len(n.links)!=1: continue
            l=n.links[0]; c[(l.lanes_to_other_node,l.lanes_from_other_node,int(n.state_flags))]+=1
    print(d,c)
