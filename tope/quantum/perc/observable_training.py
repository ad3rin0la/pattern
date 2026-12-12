"""Grouped multi-observable conservative training and independent cap audit.

Missing labels are masked, never counted as zero. All four electric
response orders and every spin order are reported separately. Reference
conventions must be explicit contexts; validation chooses checkpoint and
caps, test is evaluated only after selection.
"""
import math
import torch
from .observable_potential import CHANNELS,ObservablePERC

DEFAULT_TOL=dict(energy=.03,forces=.1,spin=.005,response1=.001,response2=.001,response3=.001,response4=.001,coefficient=.01,coefficient_force=.1)

def validate_records(rows):
    ids=set();groups={};contexts=set()
    for r in rows:
        if r["id"] in ids or r["split"] not in ("train","validation","test") or groups.setdefault(r["family"],r["split"])!=r["split"]:raise ValueError("duplicate or family leakage")
        ids.add(r["id"])
        if not any(r.get(k) is not None for k in ("energy","forces","spin_coefficients","response","fragment_coefficients")):raise ValueError("no target")
        if not r.get("context"):raise ValueError("explicit reference convention required")
        z=torch.as_tensor(r["z"]);R=torch.as_tensor(r["positions"])
        if z.ndim!=1 or not len(z) or z.dtype!=torch.long or ((z<1)|(z>118)).any() or R.shape!=(len(z),3) or not torch.isfinite(R).all():raise ValueError("invalid geometry")
        if r["split"]=="train":contexts.add(r["context"])
    if set(groups.values())!={"train","validation","test"}:raise ValueError("missing split")
    if any(r["context"] not in contexts for r in rows):raise ValueError("unseen reference context; do not report as transferable chemistry")
    return tuple(sorted(contexts))

def residuals(model,row,*,training=False,caps=None):
    p=next(model.parameters());z=torch.tensor(row["z"],device=p.device)
    R=torch.tensor(row["positions"],device=p.device,dtype=p.dtype,requires_grad=True)
    kw=dict(context=row["context"],charges=row.get("charges"),direction=row.get("direction"),absolute=row.get("absolute",False),cell=row.get("cell"),caps=caps)
    E,F,d=model.energy_forces(z,R,row["groups"],create_graph=training,**kw)
    zero=E*0;out={}
    if row.get("energy") is not None:out["energy"]=(E-R.new_tensor(row["energy"])).reshape(1)/len(z)
    if row.get("forces") is not None:
        v=R.new_tensor(row["forces"])
        if v.shape!=F.shape:raise ValueError("force shape mismatch")
        out["forces"]=(F-v).flatten()
    if row.get("spin_coefficients") is not None:
        for k in range(2,7):
            a=[d["spin"].get(tuple(v["sites"]),zero)-v["value"] for v in row["spin_coefficients"] if len(v["sites"])==k]
            if a:out[f"spin{k}"]=torch.stack(a)
    if row.get("response") is not None:
        if row.get("cell") is not None:raise ValueError("periodic response convention undefined")
        if len(row["response"])!=4:raise ValueError("four response coefficients required")
        for j,v in enumerate(row["response"],1):
            if v is not None:out[f"response{j}"]=(d["response"][j-1]-v).reshape(1)
    if row.get("fragment_coefficients") is not None:
        es=[];fs=[]
        for v in row["fragment_coefficients"]:
            s=tuple(v["sites"]);e=d["coefficients"].get(s,zero)
            es.append(e-v["energy"])
            if v.get("forces") is not None:
                cf=-torch.autograd.grad(e,R,create_graph=training,retain_graph=True)[0]
                fs.append((cf-R.new_tensor(v["forces"])).flatten())
        if es:out["coefficient"]=torch.stack(es)
        if fs:out["coefficient_force"]=torch.cat(fs)
    if any(not torch.isfinite(v).all() for v in out.values()):raise RuntimeError("nonfinite residual")
    return out,d

def tolerance(key,tol):
    return tol.get(key,tol["spin"]) if key.startswith("spin") else tol[key]

def loss(model,row,tol,*,cost_weight=0.):
    out,d=residuals(model,row,training=True)
    # Equal weight per available observable, not per raw tensor entry.
    # Group spin orders so numerous higher orders do not dominate E/F.
    parts={k:(v/tolerance(k,tol)).square().mean() for k,v in out.items()}
    spin=[parts.pop(k) for k in list(parts) if k.startswith("spin")]
    if spin:parts["spin"]=torch.stack(spin).mean()
    response=[parts.pop(k) for k in list(parts) if k.startswith("response")]
    if response:parts["response"]=torch.stack(response).mean()
    return torch.stack(list(parts.values())).mean()+cost_weight*d["cost_proxy"]/max(1,len(row["groups"]))

def evaluate(model,rows,tol,*,caps=None):
    model.eval();values={};activities={};families={}
    for r in rows:
        err,d=residuals(model,r,caps=caps)
        for k,v in err.items():
            x=v.detach().flatten();values.setdefault(k,[]).append(x)
            families.setdefault(r["family"],{}).setdefault(k,[]).append(x)
        for k,(o,g) in d["gates"].items():
            activities.setdefault(k,[]).append((o[:,None]*g).detach().sum().item())
    def stats(data):
        report={}
        for k,vs in data.items():
            x=torch.cat(vs);rmse=float(x.square().mean().sqrt())
            report[k]=dict(rmse=rmse,mae=float(x.abs().mean()),max_abs=float(x.abs().max()),count=x.numel(),normalized=rmse/tolerance(k,tol),accepted=rmse<=tolerance(k,tol))
        return report
    a=stats(values);required=("energy","forces","spin2","spin3","spin4","spin5","spin6","response1","response2","response3","response4")
    missing=[k for k in required if k not in a]
    family_reports={k:stats(v) for k,v in families.items()}
    strict=all(x["accepted"] for f in family_reports.values() for x in f.values())
    return dict(metrics=a,by_family=family_reports,missing=missing,strict_family_accepted=not missing and strict,
                accepted=not missing and all(v["accepted"] for v in a.values()),worst_normalized=max((v["normalized"] for v in a.values()),default=float("inf")),
                activity={k:sum(v)/len(v) for k,v in activities.items()})

def select_caps(model,validation,tol,*,orders=(2,3,4,5,6),ranks=(1,2,4,8,16)):
    """Greedy independent caps on frozen weights, validation only.

    E/F are jointly audited because forces are gradients of the same
    energy. A failing full chart cannot be certified by this search. Every change
    must preserve all currently passing targets and not worsen any
    failing target beyond numerical tolerance; final full audit required.
    """
    caps=dict(model.caps);base=evaluate(model,validation,tol,caps=caps)
    hist=[]
    for name in CHANNELS:
        kmax,rmax=caps[name]
        candidates=sorted({(k,r) for k in (*orders,kmax) for r in (*ranks,rmax) if 2<=k<=kmax and 1<=r<=rmax},key=lambda x:(x[0]*x[1],x))
        before=base["metrics"]
        for k,r in candidates:
            if (k,r)==caps[name]:continue
            trial=dict(caps,**{name:(k,r)})
            report=evaluate(model,validation,tol,caps=trial)
            ok=set(report["metrics"])==set(before) and all(v["normalized"]<=max(1.,before[m]["normalized"])+1e-8 for m,v in report["metrics"].items())
            hist.append(dict(channel=name,order=k,rank=r,accepted=ok,worst=report["worst_normalized"]))
            if ok:caps=trial;base=report;break
    return caps,base,hist

def train_observables(rows,*,caps=None,width=16,epochs=50,lr=.002,seed=0,tol=None,adaptive=True,cost_weight=1e-5,select=True,representations=None):
    contexts=validate_records(rows);tol=dict(DEFAULT_TOL if tol is None else tol)
    if any(not math.isfinite(v) or v<=0 for v in tol.values()):raise ValueError("positive finite tolerances")
    torch.manual_seed(seed)
    model=ObservablePERC(width,caps,contexts,adaptive=adaptive,representations=representations).double()
    # Train-only composition offset for absolute periodic labels; never
    # fit offsets to validation/test energies. The offset has zero force.
    with torch.no_grad():
        for ci,ctx in enumerate(contexts):
            a=[r for r in rows if r["split"]=="train" and r["context"]==ctx and r.get("absolute") and r.get("energy") is not None]
            if a:
                X=torch.stack([torch.bincount(torch.tensor(r["z"]),minlength=119).double() for r in a])
                y=torch.tensor([r["energy"] for r in a],dtype=torch.double)
                model.absolute_offsets[ci]=torch.linalg.pinv(X)@y
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    parts={s:[r for r in rows if r["split"]==s] for s in ("train","validation","test")}
    best=None;score=float("inf");history=[]
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(parts["train"])).tolist():
            opt.zero_grad();v=loss(model,parts["train"][i],tol,cost_weight=cost_weight)
            v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        a=evaluate(model,parts["validation"],tol)
        value=a["worst_normalized"]
        history.append(dict(epoch=epoch+1,worst=value))
        if value<score:score=value;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    if best is None:raise RuntimeError("no finite validation checkpoint")
    model.load_state_dict(best)
    full=evaluate(model,parts["validation"],tol)
    selected,validation,search=select_caps(model,parts["validation"],tol) if select else (dict(model.caps),full,[])
    test=evaluate(model,parts["test"],tol,caps=selected)
    # The primary joint audit uses only examples carrying ALL four target types.
    def joint(part):
        subset=[r for r in part if all(r.get(k) is not None for k in ('energy','forces','spin_coefficients','response'))]
        return evaluate(model,subset,tol,caps=selected) if subset else None
    model.selected_caps=selected
    return model,dict(joint_validation=joint(parts['validation']),joint_test=joint(parts['test']),contexts=contexts,tolerances=tol,selected_caps=selected,validation_full=full,validation=validation,test=test,cap_search=search,training_history=history)


def load_observable_checkpoint(path,*,device="cpu"):
    """Load a trusted PERC checkpoint with the exact audited cap metadata.

    A checkpoint is not automatically a certified model. Consult its
    accompanying held-out audit before binding a production solver.
    """
    q=torch.load(path,map_location=device,weights_only=True)
    model=ObservablePERC(q["width"],q["caps"],q["contexts"],adaptive=q["adaptive"],representations=q.get("representations")).double().to(device)
    model.load_state_dict(q["state_dict"])
    model.selected_caps=q["selected_caps"]
    model.eval()
    return model

def audit_observable_configuration(model,row,tol,*,caps=None,require=("energy","forces","spin2","spin3","spin4","spin5","spin6","response1","response2","response3","response4")):
    """Independent runtime reference check; never hard-switch the PES.

    The caller supplies actual reference labels in the same context.
    Missing required targets cause refusal rather than acceptance.
    """
    v=evaluate(model,[row],tol,caps=caps)
    absent=[k for k in require if k not in v["metrics"]]
    bad=[k for k,x in v["metrics"].items() if not x["accepted"]]
    if absent or bad:raise RuntimeError(f"observable audit failed: missing={absent}, outside tolerances={bad}")
    return v
