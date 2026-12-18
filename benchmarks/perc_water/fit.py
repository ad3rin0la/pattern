import torch
from tope.quantum.perc.angular import AngularCCANN
from tope.quantum.perc.water import messages
import json


def fit_angular(rows):
    torch.manual_seed(153)
    torch.set_num_threads(1)
    net = AngularCCANN(6,atomic_energies=[0.]*9).double()
    q = torch.tensor([r[0] for r in rows],dtype=torch.double,requires_grad=True)
    a,b,t = q.unbind(1)
    zero = a*0
    x = torch.stack([zero,zero,zero,a,zero,zero,b*t.cos(),b*t.sin(),zero],1).reshape(-1,3,3)
    z = torch.tensor([[8,1,1]]).expand(len(rows),3)
    # Fit the symmetric polynomial and the last angular layer simultaneously.
    saved = []
    hook = net.read[-1].register_forward_pre_hook(lambda m,args: saved.append(args[0]))
    net(z,x)
    hook.remove()
    hidden = (saved[0]-saved[1]).sum(1)
    rep = (16*torch.exp(-3*a)/a + 16*torch.exp(-3*b)/b +
           2*torch.exp(-3*(x[:,1]-x[:,2]).norm(dim=1))/(x[:,1]-x[:,2]).norm(dim=1))*5
    design = torch.cat([torch.stack([messages(v) for v in q]),hidden],1)
    def grad(y):
        return torch.autograd.grad(y.sum(),q,retain_graph=True)[0]
    jac = torch.stack([grad(y) for y in design.unbind(1)],2)
    A = torch.cat([design[:,None].detach(),jac*.05],1)
    B = torch.tensor([[e]+g for _,e,g in rows],dtype=torch.double)
    B[:,0] -= rep.detach()
    B[:,1:] = (B[:,1:]-grad(rep))*.05
    penalty = torch.eye(A.size(2),dtype=q.dtype)[-6:]*1e-5
    w = torch.linalg.lstsq(torch.vstack([A[:36].flatten(0,1),penalty]),
                           torch.cat([B[:36].flatten(),q.new_zeros(6)])).solution
    err = (A[36:]@w-B[36:]).abs()
    print("MAE", (err.mean(0)/q.new_tensor([1,.05,.05,.05])).tolist())
    net.read[-1].weight.data.copy_(w[-6:][None])
    print(json.dumps(dict(poly=w[:-6].tolist(),net={k:v.tolist() for k,v in net.state_dict().items()})))

if __name__ == '__main__':
    from pathlib import Path
    fit_angular([json.loads(line) for line in Path(__file__).with_name("labels.jsonl").read_text().splitlines()])
