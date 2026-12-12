"""Joint hierarchical delta training, ensemble acquisition and family calibration.

Records carry matched residual targets (eV, eV/A, dimensionless field
Taylor tensors), optional spin tensors and explicit fidelity. The
calibration and test families cannot enter training or acquisition.
"""
import math
import torch
from .hierarchical_observables import HierarchicalObservablePERC
from .global_complex import GlobalComplex
from .observable_calibration import calibrate_observables

TOL=dict(energy=.03,forces=.1,spin2=.005,spin3=.005,spin4=.005,spin5=.005,spin6=.005,spin_tensor2=.005,spin_tensor4=.005,
         response1=.001,response2=.001,response3=.001,response4=.001)

def check_splits(rows):
    groups={};ids=set()
    for r in rows:
        s=r["split"];g=r["family"]
        if s not in ("train","validation","calibration","test") or groups.setdefault(g,s)!=s or r["id"] in ids:raise ValueError("split leakage or duplicate")
        ids.add(r["id"])
    if set(groups.values())!={"train","validation","calibration","test"}:raise ValueError("four independent family splits required")
    contexts={r["context"] for r in rows if r["split"]=="train"}
    if any(r["context"] not in contexts for r in rows):raise ValueError("unseen reference context")
    return tuple(sorted(contexts))

def prediction(model,r,*,training=False,caps=None):
    p=next(model.parameters());R=torch.tensor(r["positions"],dtype=p.dtype,device=p.device,requires_grad=True)
    z=torch.tensor(r["z"],device=p.device);groups=r["groups"]
    tree=GlobalComplex.from_groups(r["hierarchy"],len(groups))
    qs=tuple(tuple(x) for x in r.get("spin_queries",[]))
    E,F,d=model.energy_forces(z,R,groups,context=r["context"],hierarchy=tree,charges=r.get("charges"),fidelity=r["fidelity"],spin_queries=qs,caps=caps,create_graph=training)
    out=dict(energy=E.reshape(1)/len(z),forces=F.flatten())
    for k in range(2,7):
        keys=[s for s in qs if len(s)==k]
        if keys:out[f"spin{k}"]=torch.stack([d["spin"].get(s,E*0) for s in keys])
        if keys and k in (2,4):
            out[f"spin_tensor{k}"]=torch.stack([d["spin_tensors"].get(s,R.new_zeros((3,)*k)) for s in keys]).flatten()
    for j,t in enumerate(d["cartesian"],1):out[f"response{j}"]=t.flatten()
    return out,d

def targets(r,p):
    out={}
    if r.get("energy") is not None:out["energy"]=p.new_tensor([r["energy"]/len(r["z"])])
    if r.get("forces") is not None:out["forces"]=p.new_tensor(r["forces"]).flatten()
    for k in range(2,7):
        if str(k) in r.get("spin",{}):out[f"spin{k}"]=p.new_tensor(r["spin"][str(k)]).flatten()
        if str(k) in r.get("spin_tensors",{}):out[f"spin_tensor{k}"]=p.new_tensor(r["spin_tensors"][str(k)]).flatten()
    for j,x in enumerate(r.get("cartesian") or [],1):out[f"response{j}"]=p.new_tensor(x).flatten()
    return out

def errors(model,r,*,training=False,caps=None):
    p,d=prediction(model,r,training=training,caps=caps);t=targets(r,p["energy"])
    if not t or any(k not in p or p[k].shape!=v.shape for k,v in t.items()):raise ValueError("missing or misaligned targets")
    e={k:p[k]-v for k,v in t.items()}
    if any(not torch.isfinite(v).all() for v in e.values()):raise RuntimeError("nonfinite reference residual")
    return e,d

def normalized_loss(e,tol):
    # Balance physical task groups, not the number of tensor entries.
    groups={}
    for k,v in e.items():
        group="spin" if k.startswith("spin") else "response" if k.startswith("response") else k
        groups.setdefault(group,[]).append((v/tol[k]).square().mean())
    return torch.stack([torch.stack(v).mean() for v in groups.values()]).mean()

def metrics(models,rows,tol):
    sums={};counts={};families={}
    for r in rows:
        ps=[prediction(m,r)[0] for m in models];t=targets(r,ps[0]["energy"])
        for k,v in t.items():
            d=torch.stack([p[k].detach() for p in ps]).mean(0)-v
            e=float(d.square().sum());n=d.numel()
            sums[k]=sums.get(k,0)+e;counts[k]=counts.get(k,0)+n
            fam=families.setdefault(r["family"],{});a,b=fam.get(k,(0.,0));fam[k]=(a+e,b+n)
    report={k:dict(rmse=math.sqrt(sums[k]/counts[k]),count=counts[k],normalized=math.sqrt(sums[k]/counts[k])/tol[k]) for k in sums}
    f={g:{k:math.sqrt(a/b)/tol[k] for k,(a,b) in x.items()} for g,x in families.items()}
    return dict(metrics=report,families=f,missing=sorted(set(tol)-set(report)),accepted=set(tol)<=set(report) and all(x<=1 for d in f.values() for x in d.values()),
                worst=max((x for d in f.values() for x in d.values()),default=float("inf")))

def fit_hierarchical(rows,*,caps,width=8,epochs=15,seeds=(0,1),tol=None,lr=.002,cost_weight=1e-5,adaptive=True):
    tol=dict(TOL if tol is None else tol);contexts=check_splits(rows)
    if epochs<1 or not seeds or any(v<=0 or not math.isfinite(v) for v in tol.values()):raise ValueError("invalid training controls")
    parts={s:[r for r in rows if r["split"]==s] for s in ("train","validation","calibration","test")}
    models=[]
    for seed in seeds:
        torch.manual_seed(seed);m=HierarchicalObservablePERC(width,caps,contexts,adaptive=adaptive).double();opt=torch.optim.Adam(m.parameters(),lr=lr)
        best=None;bestscore=float("inf")
        for epoch in range(epochs):
            m.train()
            for i in torch.randperm(len(parts["train"])).tolist():
                r=parts["train"][i];opt.zero_grad()
                e,d=errors(m,r,training=True)
                l=normalized_loss(e,tol)+cost_weight*d["cost_proxy"]/len(r["groups"])
                l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);opt.step()
            m.eval();v=metrics([m],parts["validation"],tol)["worst"]
            if v<bestscore:bestscore=v;best={k:x.detach().clone() for k,x in m.state_dict().items()}
        if best is None:raise RuntimeError("no finite checkpoint")
        m.load_state_dict(best);m.eval();models.append(m)
    # Freeze model ensemble before calibration. Calibrate maximum normalized
    # RMS error across each family; no claim under chemical distribution shift.
    rec=[]
    for r in parts["calibration"]:
        u=ensemble_scores(models,r,tol,with_reference=True);rec.append(dict(group=r["family"],**u))
    excluded={r["family"] for r in rows if r["split"]!="calibration"}
    cal=calibrate_observables(rec,tuple(tol),excluded_groups=excluded)
    test=metrics(models,parts["test"],tol)
    joint_test=metrics(models,[r for r in parts["test"] if r["fidelity"]=="high" and r.get("cartesian") and r.get("spin_tensors")],tol)
    coverage=[]
    for r in parts["test"]:
        u=ensemble_scores(models,r,tol,with_reference=True);upper=cal.upper(u["predicted"])
        coverage.append(dict(id=r["id"],accepted=cal.accepted(u["predicted"])[0],covered=all(v<=upper[k] for k,v in u["actual"].items())))
    return models,dict(validation=metrics(models,parts["validation"],tol),test=test,joint_test=joint_test,gate_summary=gate_statistics(models,parts["validation"]),
         calibration=dict(margins={k:(v if math.isfinite(v) else None) for k,v in cal.margins.items()},groups=cal.group_counts,alpha=cal.alpha),coverage=coverage),cal

def ensemble_scores(models,row,tol,*,with_reference=False):
    if len(models)<2:raise ValueError("ensemble needs at least two models")
    ps=[prediction(m,row)[0] for m in models]
    out={};actual={}
    t=targets(row,ps[0]["energy"]) if with_reference else {}
    for k in tol:
        if k not in ps[0] or any(k not in p for p in ps):continue
        x=torch.stack([p[k].detach() for p in ps]);out[k]=float(x.std(0,unbiased=False).square().mean().sqrt())/tol[k]
        if k in t:actual[k]=float((x.mean(0)-t[k]).square().mean().sqrt())/tol[k]
    return dict(predicted=out,actual=actual)

def acquire_observable_batch(models,pool,tol,budget,*,calibration=None,excluded_families=(),reference=None):
    """Rank unlabeled pool by worst observable disagreement / tolerance.

    Uncertifiable channels receive reference priority. No test/calibration
    target is accessed. Reference callback optionally returns a labelled row.
    The returned batch can be appended to training in a new fit round.
    """
    if budget<1:raise ValueError("positive budget required")
    if any(r["family"] in excluded_families or r.get("split") not in ("pool","train") for r in pool):raise ValueError("protected family in acquisition pool")
    scores=[]
    for r in pool:
        p=ensemble_scores(models,r,tol)["predicted"]
        u=calibration.upper(p) if calibration else {k:p.get(k,float("inf")) for k in tol}
        # Infinity means not certifiable; disagreement breaks ties.
        scores.append((max(u.values()),max(p.values(),default=0.),r["id"],r))
    chosen=sorted(scores,key=lambda x:(-x[0],-x[1],x[2]))[:budget]
    return [dict(id=r["id"],priority=None if not math.isfinite(a) else a,disagreement=b,
                 record=reference(r) if reference else r) for a,b,_,r in chosen]


def active_learning_round(models,rows,pool,tol,budget,oracle):
    """Acquire and label new training records without using protected labels.

    The oracle returns a record or a list of matched low/high records.
    A caller may refit from scratch on the returned corpus. Calibration
    and test families are not used to rank candidates.
    """
    protected={r["family"] for r in rows if r["split"]!="train"}
    selected=acquire_observable_batch(models,pool,tol,budget,excluded_families=protected)
    new=[];fail=[]
    ids={r["id"] for r in rows}
    for x in selected:
        try:
            result=oracle(x["record"])
            result=result if isinstance(result,list) else [result]
            if not result:raise ValueError("empty oracle result")
            seen=set()
            for r in result:
                if r["family"]!=x["record"]["family"] or r["family"] in protected or r["split"]!="train" or r["id"] in ids or r["id"] in seen:raise ValueError("invalid or protected oracle record")
                seen.add(r["id"])
            ids.update(seen);new.extend(result)
        except Exception as exc:fail.append(dict(id=x["id"],error=str(exc)))
    return list(rows)+new,dict(selected=[{k:v for k,v in x.items() if k!="record"} for x in selected],added=len(new),failures=fail)


def gate_statistics(models,rows):
    """Report active order/rank/spatial/fidelity on validation geometries.

    These are continuous activity measures, not measured kernel savings.
    """
    values={}
    for m in models:
        for row in rows:
            _,d=prediction(m,row)
            for (fidelity,channel),entries in d["gates"].items():
                for (_,k),(o,g,sp,fi) in entries.items():
                    key=f"{fidelity}/{channel}/order{k}"
                    v=[float(o.detach()),float(g.detach().sum()),float(sp.detach()),float(fi.detach())]
                    if key not in values:values[key]=[0.,0.,0.,0.,0]
                    a=values[key]
                    for i,x in enumerate(v):a[i]+=x
                    a[4]+=1
    return {k:dict(order_gate=v[0]/v[4],rank_activity=v[1]/v[4],fine_spatial_gate=v[2]/v[4],fidelity_gate=v[3]/v[4],count=v[4]) for k,v in values.items()}
