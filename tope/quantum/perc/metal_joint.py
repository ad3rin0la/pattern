"""Spin/charge-aware joint order, rank, spatial and precision error controller.

Measured E/F jets must share the same reference convention; last is reference.
Numerical precision candidates are audit-only, not differentiable PES charts.
"""
import math
import torch
from torch import nn
from .compression.learned_resolution import ResolutionCCANN
from .compression.joint_resolution import candidate_weights

class MetalJointController(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.backbone=ResolutionCCANN(width,width=width)
        self.state=nn.Linear(2,width)
        self.head=nn.Sequential(nn.Linear(width+4,width),nn.SiLU(),nn.Linear(width,2),nn.Softplus())
    def forward(self,z,R,cells,descriptors,charge,spin):
        h,_=self.backbone(z,R,cells,local=True)
        h=h+self.state(h.new_tensor([charge,spin]))
        d=torch.log1p(descriptors.to(h))/h.new_tensor([2.,6.,2.,5.])
        return self.head(torch.cat((h.expand(len(d),-1),d),-1))

def unpack(row):
    z=torch.tensor(row["z"],dtype=torch.long)
    R=torch.tensor(row["positions"],dtype=torch.float32)
    D=torch.tensor(row["descriptors"],dtype=R.dtype)
    E=torch.tensor(row["energies"],dtype=R.dtype)
    F=torch.tensor(row["forces"],dtype=R.dtype)
    C=torch.tensor(row["costs"],dtype=R.dtype)
    k=len(E)
    if R.shape!=(len(z),3) or D.shape!=(k,4) or F.shape!=(k,*R.shape) or C.shape!=(k,) or k<2 or (C<=0).any() or (D<0).any() or not all(torch.isfinite(t).all() for t in (R,D,E,F,C)):
        raise ValueError("invalid joint record")
    return z,R,tuple(tuple(c) for c in row["cells"]),D,E,F,C

def metal_joint_jet(model,row,et,ft,*,margin=0.,training=False):
    z,R,cells,D,E,F,C=unpack(row)
    R.requires_grad_(True)
    pred=model(z,R,cells,D[:-1],row["charge"],row["spin"])
    target=torch.log1p(torch.stack(((E[:-1]-E[-1]).abs()/et,
                      (F[:-1]-F[-1]).flatten(1).norm(dim=1)/ft),-1))
    w=candidate_weights(pred,margin)
    e=(w*E).sum()
    f=(w[:,None,None]*F).sum(0)-torch.autograd.grad(e,R,create_graph=training,retain_graph=True)[0]
    # At each reference point only; the supplied jets are not a global PES.
    de=(e-E[-1]).abs()/et;df=(f-F[-1]).norm()/ft
    cost=((1-torch.exp(-w/.05))*C).sum()/C[-1]
    err=pred-target
    loss=(err.square()*(1+(err<0).to(err))).mean()+torch.relu(de-1).square()+torch.relu(df-1).square()
    return loss,cost,de,df,pred,target,w

def train_metal_joint(rows,*,et,ft,epochs=30,width=24,seed=0,cost_weight=.1,alpha=.1):
    if min(et,ft)<=0 or epochs<1 or not 0<alpha<1:raise ValueError("invalid training controls")
    groups={};parts={s:[] for s in ("train","calibration","test")}
    if len({r["reference"] for r in rows})!=1:raise ValueError("inconsistent reference")
    for r in rows:
        if r["split"] not in parts or groups.setdefault(r["group"],r["split"])!=r["split"]:raise ValueError("group leakage")
        parts[r["split"]].append(r)
    if any(not p for p in parts.values()):raise ValueError("three nonempty splits required")
    torch.manual_seed(seed);m=MetalJointController(width)
    opt=torch.optim.Adam(m.parameters(),lr=.002)
    for _ in range(epochs):
        for i in torch.randperm(len(parts["train"])).tolist():
            a=metal_joint_jet(m,parts["train"][i],et,ft,training=True)
            l=a[0]+cost_weight*a[1]
            opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);opt.step()
    m.eval();scores={}
    for r in parts["calibration"]:
        a=metal_joint_jet(m,r,et,ft)
        v=float((a[5]-a[4]).amax().clamp_min(0).detach())
        scores[r["group"]]=max(v,scores.get(r["group"],0.))
    k=math.ceil((len(scores)+1)*(1-alpha))
    margin=sorted(scores.values())[k-1] if k<=len(scores) else float("inf")
    report=[]
    for r in parts["test"]:
        a=metal_joint_jet(m,r,et,ft,margin=margin);w=a[6].detach()
        report.append(dict(group=r["group"],energy_error=float(a[2].detach())*et,
                           force_error=float(a[3].detach())*ft,
                           pass_tolerance=bool(a[2]<=1 and a[3]<=1),weights=w.tolist()))
    return m,dict(margin=margin if math.isfinite(margin) else None,
                  force_reference=not math.isfinite(margin),test=report,
                  note="pointwise jets; precision candidates audit only; no measured speedup")
