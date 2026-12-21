import json, torch
from tope.quantum.perc.many_body import ManyBody
torch.set_default_dtype(torch.double)
torch.set_num_threads(1)
weights={"atoms":{}}
groups={}
for path in ("data.jsonl","spin.jsonl"):
    for line in open(path):
        z,x,m,e=json.loads(line)
        if len(z)==3 and abs(x[2][0]-.93)<1e-7 and abs(x[0][0]+.93)<1e-7: continue
        if len(z)==1:
            weights["atoms"][str(z[0])]=e
            continue
        model=ManyBody(weights,m)
        a,b=model.features(torch.tensor(z),torch.tensor(x))
        groups.setdefault(model.key(torch.tensor(z)),[]).append((a,e-b-sum(weights["atoms"][str(i)] for i in z)))
for key,rows in groups.items():
    a,y=zip(*rows)
    a=torch.stack(a)
    scale=torch.tensor({2:[1.,1.,4.,4.],3:[1.6,1.,4.,3.,1.],4:[3.,2.,6.,4.,3.,2.]}[len(key.split('_')[0])])
    K=torch.exp(-((a[:,None]-a)/scale).square().sum(-1))
    alpha=torch.linalg.solve(K+1e-10*torch.eye(len(K)),torch.stack(y))
    weights[key]=[a.tolist(),alpha.tolist(),scale.tolist()]
json.dump(weights,open("many.json","w"))
