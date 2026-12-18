import json
import torch
from tope.quantum.perc.angular import AngularCCANN


def train(rows,seed):
    torch.manual_seed(seed)
    net = AngularCCANN().double()
    z = torch.zeros(len(rows),4,dtype=torch.long)
    x = torch.zeros(len(rows),4,3,dtype=torch.double)
    forces = torch.zeros_like(x)
    y = torch.tensor([r[4] for r in rows],dtype=torch.double)
    for i,(_,_,a,b,_,f) in enumerate(rows):
        z[i,:len(a)] = torch.tensor(a)
        x[i,:len(a)] = torch.tensor(b,dtype=torch.double)
        forces[i,:len(a)] = torch.tensor(f,dtype=torch.double)
    x.requires_grad_()
    opt = torch.optim.Adam(net.parameters(),lr=.012)
    def closure():
        opt.zero_grad()
        x.grad = None
        e = net(z,x)
        f = -torch.autograd.grad(e.sum(),x,create_graph=True)[0]
        loss = (e-y).square().mean()+.15*(f-forces).square().mean()
        loss.backward()
        return loss
    for _ in range(250):
        opt.step(closure)
    opt = torch.optim.LBFGS(net.parameters(),max_iter=300,line_search_fn="strong_wolfe")
    opt.step(closure)
    print(seed,closure().item(),flush=True)
    with open(f"angular{seed}.json","w") as out:
        json.dump({k:v.tolist() for k,v in net.state_dict().items()},out,allow_nan=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows = [r for r in map(json.loads,open("angular.jsonl")) if r[1]=="fit"]
    assert len(rows)==268
    for seed in range(3):
        train(rows,seed)
