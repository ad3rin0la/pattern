"""Masked multifidelity supervision and symmetric two-task gradient projection."""
import math
import torch

def projected_step(optimizer,model,energy_loss,force_loss,auxiliary=None,*,project=True):
    """Project conflicting E/F gradients in original gradient space.

    Auxiliary losses are added after projection; this is not guaranteed
    to find a global Pareto optimum. Parameters unused by a task get zero.
    """
    params=[p for p in model.parameters() if p.requires_grad]
    losses=[l for l in (energy_loss,force_loss) if l is not None]
    if not losses:raise ValueError("at least one E/F target required")
    def grad(loss):
        g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return [torch.zeros_like(p) if a is None else a for p,a in zip(params,g)]
    gs=[grad(l) for l in losses]
    dot=None
    if len(gs)==2:
        a,b=gs;dot=sum((u*v).sum() for u,v in zip(a,b))
        if project and float(dot)<0:
            aa=sum(u.square().sum() for u in a).clamp_min(1e-20)
            bb=sum(v.square().sum() for v in b).clamp_min(1e-20)
            gs=[[u-dot/bb*v for u,v in zip(a,b)],[v-dot/aa*u for u,v in zip(a,b)]]
    extra=grad(auxiliary) if auxiliary is not None else [torch.zeros_like(p) for p in params]
    optimizer.zero_grad()
    for i,p in enumerate(params):p.grad=(sum(g[i] for g in gs)+extra[i]).detach()
    torch.nn.utils.clip_grad_norm_(params,10.)
    optimizer.step()
    return None if dot is None else float(dot.detach())

def sample_losses(model,row,*,training=True,force_weight=1.,aux_weight=.1,cost_weight=0.):
    z=torch.tensor(row["z"],dtype=torch.long)
    R=torch.tensor(row["positions"],dtype=next(model.parameters()).dtype,requires_grad=True)
    kw=dict(charge=row.get("charge",0),spin=row.get("spin",0),fidelity=row["fidelity"])
    if getattr(model,"global_order",0):
        from .global_complex import GlobalComplex
        if "global_groups" not in row:raise ValueError("fixed global_groups required for global training")
        kw["global_complex"]=GlobalComplex.from_groups(row["global_groups"],len(z))
    if row.get("forces") is not None:
        E,F,d=model.energy_forces(z,R,create_graph=training,**kw)
        fl=force_weight*(F-R.new_tensor(row["forces"])).square().mean()
    else:E,d=model(z,R,diagnostics=True,**kw);F=None;fl=None
    el=None if row.get("energy") is None else ((E-row["energy"])/len(z)).square()
    aux=E*0+cost_weight*d["cost_proxy"]/len(z)
    if model.multimodal:
        for k,v in row.get("modalities",{}).items():
            if k not in d["modalities"]:raise ValueError("unknown modality label")
            t=R.new_tensor(v)
            if t.shape!=d["modalities"][k].shape:raise ValueError("modality label shape")
            aux=aux+aux_weight*(d["modalities"][k]-t).square().mean()
        if "orbital_tensors" in row:
            from .orbital_tensors import orbital_tensor_loss
            t=row["orbital_tensors"]
            # Explicit common-frame low-level inputs and high-level targets.
            # Never feed target tensors into the model.
            low=(R.new_tensor(t["low_one"]),R.new_tensor(t["low_two"]))
            high=(R.new_tensor(t["target_one"]),R.new_tensor(t["target_two"]))
            aux=aux+aux_weight*orbital_tensor_loss(model.orbital_prediction(*low),high)
    return el,fl,aux,E,F,d

def validate_rows(rows):
    groups={};ids=set()
    if not rows or len({r["reference"] for r in rows})!=1:raise ValueError("matched reference convention required")
    for r in rows:
        if r["id"] in ids or r["split"] not in ("train","validation","test") or groups.setdefault(r["group"],r["split"])!=r["split"]:
            raise ValueError("duplicate id or group leakage")
        ids.add(r["id"])
        if r.get("energy") is None and r.get("forces") is None:raise ValueError("missing target")
        z=torch.tensor(r["z"]);R=torch.tensor(r["positions"])
        if z.dtype!=torch.long or z.ndim!=1 or not len(z) or ((z<1)|(z>118)).any() or R.shape!=(len(z),3) or not torch.isfinite(R).all():raise ValueError("invalid geometry")
        if r.get("energy") is not None and not math.isfinite(r["energy"]):raise ValueError("invalid energy")
        if r.get("forces") is not None:
            f=torch.tensor(r["forces"])
            if f.shape!=R.shape or not torch.isfinite(f).all():raise ValueError("invalid forces")
    if set(groups.values())!={"train","validation","test"}:raise ValueError("missing split")
    return rows

def metrics(model,rows):
    model.eval();es=[];fs=0.;nf=0;cost=[];gaps={}
    for r in rows:
        _,_,_,e,f,d=sample_losses(model,r,training=False,aux_weight=0.)
        cost.append(float(d["cost_proxy"].detach()))
        if r.get("energy") is not None:
            err=float(e.detach())-r["energy"];es.append(abs(err)/len(r["z"]))
            gaps.setdefault((r["group"],r["fidelity"]),[]).append(err)
        if f is not None:
            df=f.detach()-f.new_tensor(r["forces"]);fs+=float(df.square().sum());nf+=df.numel()
    # Within-family relative energy error independent of constant offsets.
    ge=[abs(a-b) for g in gaps.values() for i,a in enumerate(g) for b in g[:i]]
    return dict(energy_mae_per_atom=sum(es)/len(es) if es else None,
                force_rmse=math.sqrt(fs/nf) if nf else None,relative_energy_mae=sum(ge)/len(ge) if ge else None,
                energy_count=len(es),force_components=nf,cost_proxy=sum(cost)/len(cost))

def train_multimodal(model,rows,*,epochs=30,lr=.002,force_weight=1.,aux_weight=.1,cost_weight=.001,project=True,target_fidelity=None):
    validate_rows(rows)
    if epochs<1 or lr<=0:raise ValueError("invalid training controls")
    parts={s:[r for r in rows if r["split"]==s] for s in ("train","validation","test")}
    evalparts={s:[r for r in parts[s] if target_fidelity is None or r["fidelity"]==target_fidelity] for s in ("validation","test")}
    if any(not p for p in evalparts.values()):raise ValueError("missing target fidelity in held-out split")
    opt=torch.optim.Adam(model.parameters(),lr=lr);best=None;score=float("inf");conflicts=0;steps=0
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(parts["train"])).tolist():
            a,b,c,*_=sample_losses(model,parts["train"][i],force_weight=force_weight,aux_weight=aux_weight,cost_weight=cost_weight)
            v=projected_step(opt,model,a,b,c,project=project);steps+=1;conflicts+=v is not None and v<0
        m=metrics(model,evalparts["validation"])
        value=(m["energy_mae_per_atom"] or 0.)**2+force_weight*(m["force_rmse"] or 0.)**2
        if value<score:score=value;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    if best is None:raise RuntimeError("no finite validation checkpoint")
    model.load_state_dict(best)
    return dict(validation=metrics(model,evalparts["validation"]),test=metrics(model,evalparts["test"]),gradient_conflicts=conflicts,steps=steps)
