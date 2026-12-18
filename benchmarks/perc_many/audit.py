from reference import *
from tope.quantum.perc.many_body import ManyBody
torch.set_num_threads(1)
model=ManyBody(json.load(open("many.json")))
stats=[]
def audit(z,coords):
    x=np.array(coords,float)
    t=torch.tensor(z)
    e,f=PERCMLIP(model).evaluate(t,torch.tensor(x))
    ref=lambda y:fci(y,z,sum(z)%2)
    g=np.zeros_like(x)
    for i,j in np.ndindex(x.shape):
        if (x[:,j]==0).all(): continue
        d=np.zeros_like(x)
        d[i,j]=1e-4
        g[i,j]=(ref(x-d)-ref(x+d))/2e-4
    stats.append([abs(float(e)-ref(x))/len(z),np.abs(f.numpy()-g).mean(),int(((f.numpy()*g<0)&(abs(g)>.01)).sum())])
    print(z,x[-1],stats[-1])
for z in [[1,1],[1,2],[2,2]]:
    for r in [.673,1.176,2.234]:
        audit(z,[[0,0,0],[r,0,0]])
for a,b in [(.786,1.346),(.881,1.042),(.963,.963),(.714,3.42)]:
    audit([1]*3,[[-a,0,0],[0,0,0],[b,0,0]])
for b in [.834,1.237,2.172]:
    audit([1]*4,[[0,0,0],[.74,0,0],[0,b,0],[.74,b,0]])
print("mean",np.mean(stats,axis=0),"wrong",sum(i[2] for i in stats))
audit([1]*3,[[0,0,0],[.88,0,0],[.44,.762,0]])
audit([1]*4,[[0,0,0],[.89,0,0],[0,1.12,0],[.89,1.12,0]])
