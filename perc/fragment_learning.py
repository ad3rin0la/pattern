"""Independent fragment-coefficient supervised conservative potential.

Distinct fragment order is not atom order. Explicit subset evaluation
is a small-system reference path and provides labelled error targets
for subsequent CP/TT compression. No total-energy double counting.
"""
from itertools import combinations
import math
import torch
from torch import nn

class FragmentManyBody(nn.Module):
    def __init__(self,width=32,max_order=6,fidelities=("rhf","mp2"),max_terms=20000):
        super().__init__()
        self.max_order=max_order;self.fidelities=tuple(fidelities);self.max_terms=max_terms
        self.atom=nn.Embedding(119,width)
        self.local=nn.Linear(3,width)
        self.pair=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        self.head=nn.ModuleList(nn.Sequential(nn.Linear(2*width+2,width),nn.SiLU(),nn.Linear(width,len(fidelities))) for _ in range(max_order-1))
    def coefficients(self,z,R,groups,fidelity):
        n=len(groups)
        if sorted(i for g in groups for i in g)!=list(range(len(z))) or any(not g for g in groups):raise ValueError("groups must partition atoms")
        if sum(math.comb(n,k) for k in range(2,min(n,self.max_order)+1))>self.max_terms:raise ValueError("fragment subset cap")
        level=self.fidelities.index(fidelity)
        centers=[];h=[]
        for g in groups:
            x=R[list(g)];c=x.mean(0);q=(x-c).square().sum(-1)
            centers.append(c);h.append(self.atom(z[list(g)]).mean(0)+self.local(torch.stack((R.new_tensor(len(g)).log(),q.mean(),q.square().mean()))))
        X=torch.stack(centers);H=torch.stack(h);out={}
        for k in range(2,min(n,self.max_order)+1):
            keys=list(combinations(range(n),k));idx=torch.tensor(keys,device=R.device)
            a,b=torch.triu_indices(k,k,1,device=R.device)
            d=(X[idx[:,a]]-X[idx[:,b]]).square().sum(-1)
            # smooth long-range features; asymptotic decay with maximum
            # distance approximated by a smooth sum of squared distances.
            rho=torch.stack((torch.exp(-d/4),1/(1+d),torch.log1p(d)),-1)
            p=self.pair(rho).mean(1)
            v=torch.cat((H[idx].mean(1),p,torch.stack((torch.log1p(d.mean(1)),torch.log1p(d.square().mean(1))),-1)),-1)
            e=self.head[k-2](v)[:,:level+1].sum(-1)/(1+d.mean(1))**((k-1)/2)
            out.update(zip(keys,e.unbind()))
        return out
    def forward(self,z,R,groups,fidelity):
        return sum(self.coefficients(z,R,groups,fidelity).values(),R.sum()*0)
    def energy_forces(self,z,R,groups,fidelity,*,create_graph=False):
        if not R.requires_grad:R=R.detach().requires_grad_(True)
        c=self.coefficients(z,R,groups,fidelity);e=sum(c.values(),R.sum()*0)
        f=-torch.autograd.grad(e,R,create_graph=create_graph,retain_graph=create_graph)[0]
        return e,f,c

def fragment_loss(model,row,*,training=False,force_weight=1.,coefficient_weight=1.,coefficient_force_weight=.25):
    p=next(model.parameters());z=torch.tensor(row["z"],device=p.device)
    R=torch.tensor(row["positions"],dtype=p.dtype,device=p.device,requires_grad=True)
    e,f,c=model.energy_forces(z,R,row["global_groups"],row["fidelity"],create_graph=training)
    ref={tuple(v["sites"]):v["energy"] for v in row["fragment_coefficients"]}
    if set(ref)!=set(c):raise ValueError("incomplete fragment coefficient labels")
    ce=torch.stack([c[k]-ref[k] for k in c])
    de=e-row["energy"];df=f-R.new_tensor(row["forces"])
    loss=de.square()+force_weight*df.square().mean()+coefficient_weight*ce.square().mean()
    if training and coefficient_force_weight:
        labels={tuple(v['sites']):v.get('forces') for v in row['fragment_coefficients']}
        errors=[]
        for k,val in c.items():
            if labels[k] is None:continue
            cf=-torch.autograd.grad(val,R,create_graph=True,retain_graph=True)[0]
            errors.append((cf-R.new_tensor(labels[k])).square().mean())
        if errors:loss=loss+coefficient_force_weight*torch.stack(errors).mean()
    return loss,de,df,ce

def evaluate_fragments(model,rows):
    model.eval();ae=[];ff=[];cc=[]
    for r in rows:
        _,e,f,c=fragment_loss(model,r)
        ae.append(e.detach().abs());ff.append(f.detach().flatten());cc.append(c.detach())
    return dict(energy_mae_eV=float(torch.stack(ae).mean()),force_rmse_eV_A=float(torch.cat(ff).square().mean().sqrt()),coefficient_rmse_eV=float(torch.cat(cc).square().mean().sqrt()),records=len(rows))

def train_fragments(rows,*,epochs=30,seed=0,width=24,max_order=6):
    from .pareto_training import validate_rows
    validate_rows(rows);torch.manual_seed(seed)
    model=FragmentManyBody(width,max_order).double();opt=torch.optim.Adam(model.parameters(),lr=.002)
    parts={s:[r for r in rows if r["split"]==s] for s in ("train","validation","test")}
    best=None;score=float("inf")
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(parts["train"])).tolist():
            loss,*_=fragment_loss(model,parts["train"][i],training=True)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        m=evaluate_fragments(model,parts["validation"]);v=sum(m[k]**2 for k in ("energy_mae_eV","force_rmse_eV_A","coefficient_rmse_eV"))
        if v<score:score=v;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    if best is None:raise RuntimeError("no finite model")
    model.load_state_dict(best)
    return model,dict(validation=evaluate_fragments(model,parts["validation"]),test=evaluate_fragments(model,parts["test"]))
