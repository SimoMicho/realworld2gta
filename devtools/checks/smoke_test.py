import sys,time
sys.path.insert(0,sys.argv[1])
from pathlib import Path
from rw2gta import world,pipeline,__version__
o=Path(sys.argv[2]); t=time.time()
w=world.load(42.06235670106840,-87.97770023345947,600,o/"cache")
r=pipeline.generate(w,o/"map")
print(__version__,"seconds",round(time.time()-t),r["buildings"],"buildings",len(w.gear),"field items")
