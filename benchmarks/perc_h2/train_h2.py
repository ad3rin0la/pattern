import json
import torch
from tope.quantum.perc.dmrg_teacher import DMRGTeacher
from tope.quantum.perc.hydrogen import HydrogenCCANN

torch.set_num_threads(1)
torch.manual_seed(42)
teacher = DMRGTeacher()
z = torch.ones(2, dtype=torch.long)
def sample(d):
    x = torch.tensor([[0.,0.,0.],[d,0.,0.]], dtype=torch.double)
    e = teacher.energy(z,x)
    delta = x*(1e-4/d)
    f = delta*(teacher.energy(z,x-delta)-teacher.energy(z,x+delta))/2e-8
    f[0] = -f[1]
    return z,x,x.new_tensor(e),f

data = [sample(d) for d in (.55,.60,.66,.72,.78,.85,.93,1.02,1.12,1.23,1.35,1.5)]
test = [sample(d) for d in (.58,.74,.90,1.18,1.42)]
print(test[1],flush=True)
model = HydrogenCCANN().double()
with torch.no_grad():
    model.atomic.bias.zero_()
opt = torch.optim.LBFGS(model.parameters(),max_iter=100,line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad()
    loss = sum(model.loss(s,.1) for s in data)
    loss.backward()
    return loss
opt.step(closure)
with open("h2.json","w") as out:
    json.dump({k:v.tolist() for k,v in model.state_dict().items()},out,allow_nan=False)
for group in (data,test):
    errors = []
    for a,x,e,f in group:
        u,g = model.predict(a,x)
        errors.append([abs(float(u.detach()-e)),abs(float(g[1,0]-f[1,0]))])
    print(torch.tensor(errors).mean(0))
