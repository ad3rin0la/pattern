from reference import *
from tope.quantum.perc.many_body import ManyBody
torch.set_num_threads(1)
weights=json.load(open("many.json"))
engine=PERCMLIP(ManyBody(weights))
def check(name,coords,axis,z=None):
    x=np.array(coords,dtype=float)
    z=z or [1]*len(x)
    ref=lambda y:fci(y,z,sum(z)%2)
    e,f=engine.evaluate(torch.tensor(z),torch.from_numpy(x))
    d=np.zeros_like(x)
    d[axis]=1e-4
    print(name,*[round(v,6) for v in (e.item(),ref(x),f[axis].item(),(ref(x-d)-ref(x+d))/2e-4)])

for r in (.45,.74,1.5,1.65,1.8,1.95,2.5,5.0):
    check(f"H2_{r}",[[0,0,0],[r,0,0]],(1,0))
for a,b in [(.74,4.),(.76,1.4),(.80,1.1),(.93,.93),(1.1,.80),(4.,.74)]:
    check(f"H3_{a}_{b}",[[-a,0,0],[0,0,0],[b,0,0]],(2,0))
for b in (3.,1.5,1.,.74):
    check(f"H4_{b}",[[0,0,0],[.74,0,0],[0,b,0],[.74,b,0]],(2,1))
for z in [[1,2],[2,2]]:
    for d in (.74,1.25,2.):
        check(str(z)+str(d),[[0,0,0],[d,0,0]],(1,0),z)
