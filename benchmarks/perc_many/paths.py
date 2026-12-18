from reference import *
from tope.quantum.perc.many_body import ManyBody
torch.set_num_threads(1)
model=ManyBody(json.load(open("many.json")))
for n in [2,3]:
    curves=[]
    for t in np.linspace(0,1,101):
        if n==2:
            x=np.array([[0.,0.,0.],[.74+t*4.26,0,0]])
        else:
            a=.74+.19*t**3
            b=.93+3.07*(1-t)**3
            x=np.array([[-a,0,0],[0,0,0],[b,0,0]])
        e,_=model.energy_score(torch.ones(n,dtype=torch.long),torch.tensor(x))
        curves.append([e.item(),fci(x,[1]*n,n%2)])
    y=np.array(curves)
    print(n,"endpoint",y[-1]-y[0],"max",y.max(0)-y[0])
    for col in y.T:
        print("minima",np.where(np.diff(np.sign(np.diff(col)))>0)[0]+1)
