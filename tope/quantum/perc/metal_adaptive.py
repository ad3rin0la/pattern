"""Joint conservative learned chart training for transition-metal clusters.

Fixed chart architectures and reference energy. All active charts are
evaluated in this reference implementation; activity cost is NOT speedup.
"""
import math
import torch
from torch import nn
from .foundation import PhysicalCCANN
from .metal_training import cells_for

class MetalAdaptivePotential(nn.Module):
    def __init__(self,orders=(2,3,4),width=32,r_on=4.,r_off=5.):
        super().__init__()
        self.orders=tuple(orders)
        if len(orders)<2 or sorted(set(orders))!=list(orders) or min(orders)<2 or max(orders)>6:
            raise ValueError("ascending distinct orders in [2,6] required")
        self.charts=nn.ModuleList([PhysicalCCANN(width=width,kinds=k-1,r_on=r_on,r_off=r_off) for k in orders])
        self.atom=nn.Embedding(119,width)
        self.gate=nn.Sequential(nn.Linear(width+4,width),nn.SiLU(),nn.Linear(width,len(orders)-1))
        self.r_off=r_off
    def forward(self,z,R,*,charge=0,spin=0,costs=None):
        # Smooth permutation/rotation invariant controller features.
        d2=(R[:,None]-R[None,:]).square().sum(-1)
        contact=torch.exp(-d2/9)
        feat=torch.cat((self.atom(z).mean(0),R.new_tensor([charge,spin]),
                        (contact.sum()/len(R)).reshape(1),
                        (contact.square().sum()/len(R)).reshape(1)))
        raw=self.gate(feat)
        u=((raw+1)/2).clamp(0,1)
        gate=u**3*(10-15*u+6*u*u)
        # stick breaking; higher charts enabled by earlier promotion.
        remain=R.new_ones(());weights=[]
        for p in gate:
            weights.append(remain*(1-p));remain=remain*p
        w=torch.stack(weights+[remain])
        energies=torch.stack([chart(z,R,cells_for(R,self.r_off,k),charge=charge,spin=spin)
                              for k,chart in zip(self.orders,self.charts)])
        if costs is None:
            costs=R.new_tensor([len(cells_for(R,self.r_off,k))+len(R) for k in self.orders])
        # Cost proxy weighted activity; all charts executed here.
        return (w*energies).sum(),w,(w*costs).sum(),energies
    def energy_forces(self,z,R,*,charge=0,spin=0,create_graph=False):
        if not R.requires_grad:R=R.detach().requires_grad_(True)
        e,w,c,es=self(z,R,charge=charge,spin=spin)
        f=-torch.autograd.grad(e,R,create_graph=create_graph,retain_graph=create_graph)[0]
        return e,f,w,c,es

def train_adaptive(rows,*,orders=(2,3,4),width=24,epochs=30,seed=0,lr=1e-3,
                   cost_weight=.002,force_weight=1.,chart_weight=.2):
    """Train energy/force and cost jointly; validation selects checkpoint.

    Data split leakage must have been checked via load_records. High-chart
    auxiliary supervision prevents the expensive chart becoming arbitrary.
    This controller does not certify accuracy or use rank/precision charts.
    """
    torch.manual_seed(seed)
    model=MetalAdaptivePotential(orders,width)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    parts={s:[r for r in rows if r["split"]==s] for s in ("train","validation","test")}
    if any(not v for v in parts.values()) or epochs<1:raise ValueError("empty split or invalid epochs")
    def sample(r,training):
        z=torch.tensor(r["z"],dtype=torch.long)
        R=torch.tensor(r["positions"],dtype=torch.float32,requires_grad=True)
        e,f,w,c,es=model.energy_forces(z,R,charge=r["charge"],spin=r["spin"],create_graph=training)
        de=(e-r["energy"])/len(z);df=f-torch.tensor(r["forces"])
        err=de.square()+force_weight*df.square().mean()
        return err,err+cost_weight*c/len(z)+chart_weight*((es[-1]-r["energy"])/len(z)).square(),de,df,w,c
    def metrics(rs):
        vals=[sample(r,False) for r in rs]
        return dict(energy_mae_per_atom=float(torch.stack([v[2].abs().detach() for v in vals]).mean()),
                    force_rmse=math.sqrt(sum(float(v[3].square().sum()) for v in vals)/sum(v[3].numel() for v in vals)),
                    cost_proxy=float(torch.stack([v[5].detach() for v in vals]).mean()),
                    mean_weights=torch.stack([v[4].detach() for v in vals]).mean(0).tolist(),count=len(vals))
    best=None;best_score=float("inf")
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(parts["train"])).tolist():
            loss=sample(parts["train"][i],True)[1]
            if not torch.isfinite(loss):raise RuntimeError("nonfinite adaptive loss")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        model.eval();m=metrics(parts["validation"])
        score=m["energy_mae_per_atom"]**2+force_weight*m["force_rmse"]**2
        if score<best_score:
            best_score=score;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return model,dict(orders=orders,width=width,seed=seed,reference=rows[0]["reference"],
                      validation=metrics(parts["validation"]),test=metrics(parts["test"]),
                      cost_note="weighted cell-count proxy; all charts evaluated")
