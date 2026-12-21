from reference import fci
import numpy as np, json
def sample(z,points,ms=None):
    x=np.array(points,dtype=float)
    if ms is None: ms=sum(z)%2
    print(json.dumps([z,x.tolist(),ms,fci(x,z,ms)]),flush=True)
for a in [1,2]:
    sample([a],[[0,0,0]])
for z in [[1,1],[1,2],[2,2]]:
    for d in np.arange(.38,5.51,.075):
        sample(z,[[0,0,0],[d,0,0]])
for a in np.arange(.53,1.61,.1):
    for b in np.arange(a,4.61,.10):
        sample([1]*3,[[-a,0,0],[0,0,0],[b,0,0]])
for a in [.68,.74,.81]:
    for b in np.arange(.59,3.31,.055):
        sample([1]*4,[[0,0,0],[a,0,0],[0,b,0],[a,b,0]])
for b in np.arange(.405,.96,.025):
    sample([1]*4,[[0,0,0],[.74,0,0],[0,b,0],[.74,b,0]])
for b in [.72,.73,.735,.738,.739,.741,.742,.745,.75,.76]:
    sample([1]*4,[[0,0,0],[.74,0,0],[0,b,0],[.74,b,0]])
