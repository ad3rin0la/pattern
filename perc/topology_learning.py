"""Train and calibrate prospective topology/representation decisions.

No test-family records are used during fitting. A learned policy ranks
candidates; the numerical audit, not a predicted error, accepts a result.
"""
from dataclasses import dataclass
import math
import torch
from .topology_refinement import GroupedOmissionCalibration,select_representation

def electronic_features(z,R,groups,complex,state,electronic):
    """Permutation-invariant summaries of evaluated electronic subsystems.
    Angstrom/eV conventions; no information from omitted/full-system solves.
    """
    x=torch.as_tensor(R,dtype=torch.float64).detach().cpu()
    z=torch.as_tensor(z,dtype=torch.float64).cpu()
    centers=torch.stack([x[list(g)].mean(0) for g in groups])
    d=torch.pdist(centers)
    inv=d.clamp_min(1e-6).reciprocal()
    vals=[]
    for c in sorted(complex.active):
        if c not in electronic or "density" not in electronic[c]:
            raise ValueError("native density features unavailable")
        P=electronic[c]["density"].detach().cpu().double()
        vals.append([float(P.norm()),float(P.diag().abs().sum()),float(state[2][c][0].abs())/max(1,len(c))])
    a=torch.tensor(vals,dtype=torch.double)
    return torch.cat((torch.tensor([len(z),len(groups),float(z.mean()),float(z.square().mean()),len(complex.active),max(map(len,complex.active)),float(inv.sum()),float(inv.max()) if len(inv) else 0.,float(inv.square().sum())],dtype=torch.double),a.mean(0),a.amax(0)))

@dataclass
class LogRidge:
    mean: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    keys: tuple
    training_groups: tuple
    lo: torch.Tensor
    hi: torch.Tensor

    @classmethod
    def fit(cls,records,*,ridge=1e-3):
        rows=list(records)
        if not rows or ridge<=0:raise ValueError("training data required")
        keys=tuple(sorted(rows[0][2]))
        if not keys or any(set(y)!=set(keys) for _,_,y in rows):raise ValueError("label mismatch")
        X=torch.stack([torch.as_tensor(x,dtype=torch.double).cpu() for _,x,_ in rows])
        Y=torch.tensor([[y[k] for k in keys] for _,_,y in rows],dtype=torch.double)
        if X.ndim!=2 or not torch.isfinite(X).all() or not torch.isfinite(Y).all() or (Y<0).any():raise ValueError("invalid features or labels")
        m=X.mean(0);s=X.std(0,unbiased=False).clamp_min(1e-8)
        A=torch.cat((torch.ones(len(X),1,dtype=X.dtype),(X-m)/s),1)
        I=torch.eye(A.shape[1],dtype=A.dtype);I[0,0]=0
        W=torch.linalg.solve(A.T@A+ridge*I,A.T@torch.log1p(Y))
        return cls(m,s,W,keys,tuple(sorted({g for g,_,_ in rows},key=str)),X.amin(0),X.amax(0))

    def predict(self,x,*,strict=True):
        x=torch.as_tensor(x,dtype=torch.double).cpu()
        if x.shape!=self.mean.shape or not torch.isfinite(x).all():raise ValueError("invalid features")
        if strict and ((x<self.lo-1e-9).any() or (x>self.hi+1e-9).any()):
            return {k:math.inf for k in self.keys}
        a=torch.cat((x.new_ones(1),(x-self.mean)/self.scale))
        y=torch.expm1(a@self.weights).clamp_min(0)
        return {k:float(v) for k,v in zip(self.keys,y)}

    def calibrate(self,records,*,alpha=.2):
        return GroupedOmissionCalibration.fit([(g,self.predict(x,strict=False),y) for g,x,y in records],alpha=alpha,training_groups=self.training_groups)

def representation_features(rep,context):
    c=rep.complex
    # Explicit numeric fidelity vocabulary; never silently treat unseen
    # methods as equivalent to a trained electronic method.
    vocab=("rhf","rks","dmrg","multimodal","observable")
    if rep.fidelity not in vocab:raise ValueError("untrained fidelity")
    size=[sum(len(s)==k for s in c.active) for k in range(1,7)]
    def depth(t):
        return 0 if t is None or isinstance(t,int) else 1+max(map(depth,t))
    v=[c.nsites,len(c.active),len(c.closure),rep.order,rep.rank,rep.spatial_level,int(rep.precision=="float64"),depth(rep.tree),*size,*[int(rep.fidelity==k) for k in vocab]]
    return torch.cat((torch.as_tensor(context,dtype=torch.double).flatten().cpu(),torch.tensor(v,dtype=torch.double)))

def learned_representation_search(model,candidates,context,evaluate,tolerances,*,max_evaluations=100,topology_audit=None):
    """Rank joint proposals by predicted measured cost and tolerance excess.
    Never drop a candidate solely on a prediction; audit each selected one."""
    rows=[]
    for i,r in enumerate(candidates):
        y=model.predict(representation_features(r,context))
        if "cost" not in y or any(k not in y for k in tolerances):raise ValueError("missing policy targets")
        excess=sum(max(0.,y[k]/max(t,1e-30)-1) for k,t in tolerances.items())
        rows.append((excess,y["cost"],i,r))
    rows.sort(key=lambda a:a[:3])
    return select_representation((r for _,_,_,r in rows),evaluate,tolerances,max_evaluations=max_evaluations,topology_audit=topology_audit)

def calibrated_tail_provider(model,calibration,z,R,groups):
    """Predict total omitted tail for the whole active chart.
    Candidate cell labels must be separately supplied if the candidate
    universe is nonempty; this adapter targets the isolated-fragment chart."""
    def predict(c,state,electronic):
        y=model.predict(electronic_features(z,R,groups,c,state,electronic))
        return {},calibration.inflate(y)
    return predict


def fit_joint_topology_policy(records,*,ridge=1e-3):
    """Train physical error, topology error and measured cost jointly.

    Each record is (group, Representation, context, physical_errors,
    topology_errors, measured_cost); no simulated costs inserted.
    """
    rows=[]
    for group,rep,context,physical,topology,cost in records:
        if not physical or not topology or set(physical)&set(topology) or "cost" in physical or "cost" in topology:raise ValueError("distinct physical and topology labels required")
        rows.append((group,representation_features(rep,context),{**physical,**topology,"cost":cost}))
    return LogRidge.fit(rows,ridge=ridge)


def fit_energetic_sheaf(model,records,*,steps=200,lr=.01,loss_weights=None,max_dofs=512):
    """Fit shared maps, metrics, strengths and variational response jointly.

    A record is a dict with group, resolution, features, stalk_dims,
    latent_rank, sources and any of maps, metrics, weights, stalks, energy.
    Reference labels must share the declared coordinate/energy convention.
    No holdout labels or online audit are passed into the optimizer.
    """
    from .hierarchical_incidence import energetic_sheaf_quadratic
    records=tuple(records);valid={"maps","metrics","weights","stalks","energy"}
    if not records or steps<1 or not math.isfinite(lr) or lr<=0:raise ValueError("invalid training controls")
    w={k:1. for k in valid}
    if loss_weights is not None:w.update(loss_weights)
    if set(w)!=valid or any(not math.isfinite(v) or v<0 for v in w.values()) or not any(w.values()):raise ValueError("invalid loss weights")
    opt=torch.optim.Adam(model.parameters(),lr=lr);history=[]
    for _ in range(steps):
        opt.zero_grad();losses=[]
        for row in records:
            if "group" not in row:raise ValueError("training group required")
            res=row["resolution"];dims=row["stalk_dims"]
            T,G,W=model(res,row["features"],dims,latent_rank=row["latent_rank"])
            state=energetic_sheaf_quadratic(res,dims,T,G,W,row["sources"],max_dofs=max_dofs)
            pred={"maps":T,"metrics":G,"weights":W,"stalks":state["stalks"],"energy":state["energy"]}
            terms=[]
            for k in valid:
                if k not in row or not w[k]:continue
                if k=="energy":pairs=[(pred[k],row[k])]
                else:
                    if not row[k] or set(row[k])-set(pred[k]):raise ValueError("invalid supervision keys")
                    pairs=[(pred[k][c],v) for c,v in row[k].items()]
                errors=[]
                for x,y in pairs:
                    y=torch.as_tensor(y,dtype=x.dtype,device=x.device)
                    if y.shape!=x.shape or not torch.isfinite(y).all():raise ValueError("invalid supervision label")
                    errors.append((x-y).square().mean())
                terms.append(w[k]*torch.stack(errors).mean())
            if not terms:raise ValueError("missing physical supervision")
            losses.append(torch.stack(terms).sum())
        loss=torch.stack(losses).mean()
        if not torch.isfinite(loss):raise RuntimeError("nonfinite energetic sheaf loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        history.append(float(loss.detach()))
    return dict(loss=tuple(history),training_groups=tuple(sorted({r["group"] for r in records},key=str)))

def energetic_sheaf_errors(snapshot,state,reference):
    """Independent labelled errors in common cell coordinates. Fail on
    missing active reference support, not silently compare intersections.
    Reference maps/metrics may be partial; source/energy must match chart.
    """
    import numpy as np
    errors={}
    if "energy" in reference:errors["energy"]=abs(float(state["energy"])-float(reference["energy"]))
    for name,pred in (("stalks",state["stalks"]),("metrics",snapshot.metrics),("maps",snapshot.restrictions),("weights",snapshot.weights)):
        if name not in reference:continue
        labels=reference[name];s=0.
        if not labels:raise ValueError("empty reference labels")
        for c,v in labels.items():
            if c not in pred or np.shape(pred[c])!=np.shape(v):raise ValueError("incompatible reference coordinate chart")
            s+=float(np.linalg.norm(np.asarray(pred[c])-np.asarray(v))**2)
        errors[name]=math.sqrt(s)
    return errors


def fit_nonlinear_embedding(model,records,evaluate,*,steps=100,lr=.01,loss_weights=None,heldout_groups=()):
    """Fit through audited nonlinear stationary states, not optimizer iterates.

    evaluate(model,row) returns energy and stalks; optionally W, quartic,
    beta, or other explicitly supervised dictionaries. A record has group
    and labels. Any failed stationary solve aborts; never train on an
    unverified implicit derivative. Held-out group labels are prohibited.
    """
    rows=tuple(records)
    if not rows or steps<1 or not math.isfinite(lr) or lr<=0:raise ValueError("invalid training controls")
    if any(r["group"] in heldout_groups for r in rows):raise ValueError("training/holdout leakage")
    weights={} if loss_weights is None else dict(loss_weights)
    if any(not math.isfinite(v) or v<0 for v in weights.values()):raise ValueError("invalid loss weight")
    opt=torch.optim.Adam(model.parameters(),lr=lr);history=[]
    for _ in range(steps):
        opt.zero_grad();loss=[]
        for row in rows:
            pred=evaluate(model,row)
            if "result" not in pred or not pred["result"].differentiable:raise RuntimeError("stationary implicit gradient required for training")
            terms=[]
            for k,label in row["labels"].items():
                w=weights.get(k,1.)
                if not w:continue
                if k not in pred:raise ValueError("unknown training target")
                if isinstance(label,dict):
                    if not label or set(label)-set(pred[k]):raise ValueError("invalid supervision support")
                    pairs=[(pred[k][c],v) for c,v in label.items()]
                else:pairs=[(pred[k],label)]
                errs=[]
                for x,y in pairs:
                    y=torch.as_tensor(y).to(x)
                    if x.shape!=y.shape or not torch.isfinite(y).all():raise ValueError("invalid reference label")
                    errs.append((x-y).square().mean())
                terms.append(w*torch.stack(errs).mean())
            if not terms:raise ValueError("missing supervised physical quantity")
            loss.append(torch.stack(terms).sum())
        value=torch.stack(loss).mean()
        if not torch.isfinite(value):raise RuntimeError("nonfinite embedding loss")
        value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError("nonfinite implicit gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step();history.append(float(value.detach()))
    return dict(loss=tuple(history),training_groups=tuple(sorted({r["group"] for r in rows},key=str)))
