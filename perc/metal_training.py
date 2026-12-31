"""Grouped energy/force training of spin/charge-conditioned PhysicalCCANN.

Input labels must use eV and angstrom; spin = 2 Ms. A shared reference
energy convention is mandatory. Training does not imply transferability.
"""
from itertools import combinations
import json
import math
import torch
from .foundation import PhysicalCCANN, PhysicalCell

def load_records(path):
    with open(path) as f: rows=[json.loads(line) for line in f if line.strip()]
    groups={};ids=set()
    for r in rows:
        if r["split"] not in ("train","validation","test") or not r["group"] or r["id"] in ids:
            raise ValueError("invalid split, group or duplicate record")
        ids.add(r["id"])
        if groups.setdefault(r["group"],r["split"])!=r["split"]:
            raise ValueError("chemical group leakage across splits")
        z=torch.tensor(r["z"]);R=torch.tensor(r["positions"]);F=torch.tensor(r["forces"])
        if z.ndim!=1 or not len(z) or z.dtype!=torch.long or ((z<1)|(z>118)).any() or R.shape!=(len(z),3) or F.shape!=R.shape or not torch.isfinite(R).all() or not torch.isfinite(F).all() or not math.isfinite(r["energy"]):
            raise ValueError("invalid energy/force record")
        if any(int(r[k])!=r[k] for k in ("charge","spin")):
            raise ValueError("integer charge and spin required")
        ne=int(z.sum())-int(r["charge"])
        if ne<abs(r["spin"]) or (ne+r["spin"])%2:
            raise ValueError("inconsistent spin/electron count")
    if set(groups.values())!={"train","validation","test"}: raise ValueError("three nonempty splits required")
    if len({r["reference"] for r in rows})!=1:
        raise ValueError("mixed reference conventions; use separate models")
    return rows

def cells_for(R, r_off, order):
    """All cutoff cliques up to order; costly reference enumerator."""
    d=torch.cdist(R.detach(),R.detach())
    neighbors=[set(torch.where(d[i]<r_off)[0].tolist())-{i} for i in range(len(R))]
    cells=[]
    def extend(prefix,candidates):
        if len(prefix)>=2: cells.append(PhysicalCell(tuple(prefix),kind=len(prefix)-2))
        if len(prefix)==order:return
        for j in sorted(candidates):
            extend(prefix+[j],{k for k in candidates&neighbors[j] if k>j})
    for i in range(len(R)):extend([i],{j for j in neighbors[i] if j>i})
    return tuple(cells)

def prediction(model,r,order,train=False):
    z=torch.tensor(r["z"],dtype=torch.long)
    R=torch.tensor(r["positions"],dtype=torch.float32,requires_grad=True)
    cells=cells_for(R,model.r_off,order)
    return model.energy_forces(z,R,cells,charge=r["charge"],spin=r["spin"],create_graph=train)

def evaluate(model,rows,order):
    model.eval();ae=[];pa=[];fs=0.;nf=0
    for r in rows:
        e,f=prediction(model,r,order)
        err=abs(float(e.detach())-r["energy"])
        ae.append(err);pa.append(err/len(r["z"]))
        df=f.detach()-torch.tensor(r["forces"]);fs+=float(df.square().sum());nf+=df.numel()
    return {"energy_mae_eV":sum(ae)/len(ae),"energy_mae_eV_per_atom":sum(pa)/len(pa),
            "force_rmse_eV_per_angstrom":(fs/nf)**.5,"count":len(ae)}

def train_grouped(rows,*,epochs=50,order=3,seed=0,lr=1e-3,force_weight=1.,width=32):
    if not 2<=order<=6 or epochs<1 or lr<=0 or force_weight<0:
        raise ValueError("invalid training controls")
    torch.manual_seed(seed)
    config=dict(width=width,kinds=order-1)
    model=PhysicalCCANN(**config)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="validation"]
    test=[r for r in rows if r["split"]=="test"]
    history=[];best=None;score=float("inf")
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(train)).tolist():
            r=train[i];e,f=prediction(model,r,order,True)
            loss=((e-r["energy"])/len(r["z"])).square()+force_weight*(f-torch.tensor(r["forces"])).square().mean()
            if not torch.isfinite(loss):raise RuntimeError("nonfinite training loss")
            opt.zero_grad();loss.backward();opt.step()
        m=evaluate(model,val,order);history.append(m)
        metric=m["energy_mae_eV_per_atom"]**2+force_weight*m["force_rmse_eV_per_angstrom"]**2
        if metric<score:
            score=metric;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return model,{"config":config,"order":order,"seed":seed,"reference":rows[0]["reference"],
                  "validation":evaluate(model,val,order),"test":evaluate(model,test,order),"history":history}
