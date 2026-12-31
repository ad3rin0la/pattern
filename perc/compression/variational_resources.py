"""Audited variational MPS resource search, with optional charge-block masks.

Offline, fixed-order cores per chart. Charts supply their own physically aligned
operators and topology/order metadata; the solver does not infer fermion swaps.
Costs are proxies. Feasibility is always checked in double precision.
"""
from dataclasses import dataclass
from itertools import product
import math
import torch
from .observable_resources import _inner, _expect, _canonical, _truncate, _width


@dataclass(frozen=True)
class Target:
    name: str
    value: complex
    tolerance: float


@dataclass(frozen=True)
class ChargeLayout:
    physical: tuple  # [site][local state][charge component]
    bonds: tuple     # [bond including boundaries][channel][charge component]

    def masks(self, cores):
        if len(self.physical)!=len(cores) or len(self.bonds)!=len(cores)+1:
            raise ValueError('layout length')
        if len(self.bonds[0])!=1 or any(self.bonds[0][0]):raise ValueError('left charge must be zero')
        if len(self.bonds[-1])!=1:raise ValueError('single target charge required')
        dim=len(self.bonds[0][0])
        if not dim or any(len(q)!=dim or any(int(v)!=v for v in q) for group in (*self.physical,*self.bonds) for q in group):raise ValueError('integer charge vectors required')
        out=[]
        for i,a in enumerate(cores):
            l,p,r=(torch.tensor(v,device=a.device,dtype=torch.long) for v in (self.bonds[i],self.physical[i],self.bonds[i+1]))
            if (len(l),len(p),len(r))!=a.shape:raise ValueError('layout/core shape mismatch')
            out.append(((l[:,None,None]+p[None,:,None])==r[None,None,:]).all(-1))
        return tuple(out)


def path_layout(physical, configurations):
    """One virtual channel per supplied path, merged when prefix charges coincide.

    This gives one channel per distinct charge, NOT all sector multiplicities.
    Supply a custom ChargeLayout to allow repeated charges within a bond.
    """
    p=tuple(tuple(tuple(q) for q in site) for site in physical)
    configs=tuple(tuple(c) for c in configurations)
    if not p or not configs or any(len(c)!=len(p) for c in configs):raise ValueError('invalid configurations')
    zero=tuple(0 for _ in p[0][0]); paths=[]
    for c in configs:
        q=zero;path=[q]
        for site,j in zip(p,c):
            if not isinstance(j,int) or not 0<=j<len(site):raise ValueError('invalid occupation')
            q=tuple(a+b for a,b in zip(q,site[j]));path.append(q)
        paths.append(path)
    if len({q[-1] for q in paths})!=1:raise ValueError('mixed target sectors')
    return ChargeLayout(p,tuple(tuple(sorted({q[i] for q in paths})) for i in range(len(p)+1)))


@dataclass(frozen=True)
class Chart:
    name: str
    cores: tuple
    operators: dict  # name -> MPO cores in this chart's mode ordering
    positions: object
    cells: tuple=()
    interaction_order: int=1  # caller supplied, must reflect actual chart construction
    correlation: object=None
    layout: ChargeLayout|None=None
    audit_only: tuple=()  # full operators used only in offline accuracy audits


@dataclass(frozen=True)
class Fit:
    chart: str
    ranks: tuple
    interaction_order: int
    precision: str
    cores: tuple
    values: dict
    errors: dict
    costs: dict
    feasible: bool
    objective: float
    contraction_precision: dict
    contraction_errors: dict
    audit_only: tuple


def _operator(w):return tuple(getattr(w,'cores',w))


def _validate(chart,targets):
    a=tuple(getattr(chart.cores,'cores',chart.cores));n=len(a)
    if n<2 or chart.interaction_order<1 or any(z.ndim!=3 or min(z.shape)<1 or not torch.isfinite(z).all() for z in a) or a[0].shape[0]!=1 or a[-1].shape[-1]!=1 or any(x.shape[-1]!=y.shape[0] for x,y in zip(a,a[1:])):raise ValueError('invalid chart cores')
    if not targets or len({t.name for t in targets})!=len(targets) or any(not math.isfinite(t.tolerance) or t.tolerance<0 or not math.isfinite(abs(t.value)) for t in targets):raise ValueError('invalid targets')
    ws=[_operator(chart.operators[t.name]) for t in targets]
    for w in ws:
        if len(w)!=n or w[0].shape[0]!=1 or w[-1].shape[1]!=1 or any(o.ndim!=4 or o.shape[2:]!=(z.shape[1],z.shape[1]) or not torch.isfinite(o).all() for o,z in zip(w,a)) or any(x.shape[1]!=y.shape[0] for x,y in zip(w,w[1:])):raise ValueError('invalid MPO')
    return a,ws


def target_values(cores,operators,tolerances):
    a=tuple(cores); dtype=torch.complex128 if any(z.is_complex() for z in a) or any(z.is_complex() for w in operators.values() for z in _operator(w)) else torch.float64
    a=tuple(z.to(dtype) for z in a)
    if not torch.isfinite(_inner(a,a)) or _inner(a,a).real<=0:raise ValueError('invalid reference norm')
    return tuple(Target(k,complex(_expect(a,tuple(z.to(device=a[0].device,dtype=dtype) for z in _operator(w))).item()),tolerances[k]) for k,w in operators.items())


def _cost(chart,a,ws,precision,contraction_precision):
    n=len(a);x=torch.as_tensor(chart.positions,dtype=torch.float64,device='cpu')
    if x.ndim!=2 or x.shape[0]!=n or not torch.isfinite(x).all():raise ValueError('invalid positions')
    cells=tuple(tuple(sorted(c)) for c in chart.cells)
    if any(len(c)<2 or len(set(c))!=len(c) or min(c)<0 or max(c)>=n for c in cells):raise ValueError('invalid cells')
    cw=[_width(x[list(c)]) for c in cells];corr=torch.zeros(n,n,dtype=x.dtype) if chart.correlation is None else torch.as_tensor(chart.correlation,dtype=x.dtype,device='cpu')
    if corr.shape!=(n,n) or not torch.isfinite(corr).all() or (corr<0).any() or not torch.allclose(corr,corr.T):raise ValueError('invalid correlation')
    logs=[math.log2(z.shape[-1]) for z in a[:-1]]
    # No per-chart normalization: comparisons use common physical units.
    geometry=sum(float((x[i]-x[i-1]).norm())*l for i,l in enumerate(logs,1))
    topology=sum(l*sum(w for c,w in zip(cells,cw) if c[0]<i<=c[-1]) for i,l in enumerate(logs,1))
    correlation=sum(l*float(corr[:i,i:].sum()) for i,l in enumerate(logs,1))
    # Upper-bound proxy for naive per-site contraction, not measured FLOPs.
    work=sum((1 if p=='float32' else 2)*z.shape[0]**2*z.shape[-1]**2*z.shape[1]**2*o.shape[0]*o.shape[1] for (name,p),w in zip(contraction_precision.items(),ws) if name not in chart.audit_only for z,o in zip(a,w))
    bytes_=sum(z.numel()*z.element_size() for z in a)
    return dict(geometry=geometry,topology=topology,correlation=correlation,bytes=bytes_,work=work)


def fit_cores(chart,targets,*,caps=None,precision='float64',steps=100,restarts=3,seed=0,weights=(1.,1.,1.,.01,.001)):
    """Optimize normalized expectations; accept only independent high-precision audits.

    Exact U(1)^k charge sectors when layout is supplied. Total spin S^2 is not
    enforced structurally: include a positive squared spin-residual MPO target.
    """
    targets=tuple(targets);raw,ops=_validate(chart,targets)
    if precision not in ('float32','float64') or steps<0 or restarts<1 or len(weights)!=5 or any(w<0 or not math.isfinite(w) for w in weights):raise ValueError('invalid controls')
    complex_=any(z.is_complex() for z in raw) or any(z.is_complex() for w in ops for z in w) or any(abs(complex(t.value).imag)>0 for t in targets)
    dtype=(torch.complex64 if precision=='float32' else torch.complex128) if complex_ else (torch.float32 if precision=='float32' else torch.float64)
    auditdtype=torch.complex128 if complex_ else torch.float64
    dev=raw[0].device
    if caps is not None and (len(caps)!=len(raw)-1 or any(not isinstance(k,int) or k<1 for k in caps)):raise ValueError('invalid caps')
    raw=tuple(z.detach().to(device=dev,dtype=auditdtype) for z in raw)
    if chart.layout is None:
        init=_canonical(raw);init=_truncate(init,caps)[0] if caps is not None else init
        masks=tuple(torch.ones_like(z,dtype=torch.bool) for z in init)
    else:
        init=raw;masks=chart.layout.masks(init)
        if caps is not None and any(z.shape[-1]>k for z,k in zip(init,caps)):raise ValueError('layout exceeds caps; supply smaller block chart')
    init=tuple(z.to(dtype)*m for z,m in zip(init,masks))
    ws=[tuple(z.to(device=dev,dtype=dtype) for z in w) for w in ops];wa=[tuple(z.to(device=dev,dtype=auditdtype) for z in w) for w in ops]
    lowdtype=torch.complex64 if complex_ else torch.float32
    wl=[tuple(z.to(device=dev,dtype=lowdtype) for z in w) for w in ops]
    target=[torch.tensor(complex(t.value) if complex_ else complex(t.value).real,dtype=dtype,device=dev) for t in targets]
    scales=[max(abs(t.value),t.tolerance,0.1) for t in targets]
    gen=torch.Generator(device=dev).manual_seed(seed);best=None;bestscore=None
    def audit(v):
        nonlocal best,bestscore
        a=tuple((z.detach()*m).clone() for z,m in zip(v,masks));b=tuple(z.to(auditdtype) for z in a)
        norm=float(_inner(b,b).real)
        if not math.isfinite(norm) or norm<=1e-25:return False
        vals={t.name:complex(_expect(b,w).item()) for t,w in zip(targets,wa)}
        err={t.name:abs(vals[t.name]-t.value) for t in targets};ok=all(math.isfinite(err[t.name]) and err[t.name]<=t.tolerance+1e-12 for t in targets)
        # Independently test actual low-precision contractions against the same reference.
        al=tuple(z.to(lowdtype) for z in a)
        low={t.name:abs(complex(_expect(al,w).item())-t.value) for t,w in zip(targets,wl)}
        cp={t.name:('float32' if math.isfinite(low[t.name]) and low[t.name]<=t.tolerance+1e-12 else 'float64') for t in targets}
        ce={t.name:(low[t.name] if cp[t.name]=='float32' else err[t.name]) for t in targets}
        c=_cost(chart,a,wa,precision,cp);obj=sum(v*w for v,w in zip(c.values(),weights))
        score=(not ok,max(err[t.name]/max(t.tolerance,1e-12) for t in targets))
        if bestscore is None or score<bestscore:
            bestscore=score;best=Fit(chart.name,tuple(z.shape[-1] for z in a[:-1]),chart.interaction_order,precision,a,vals,err,c,ok,obj,cp,ce,chart.audit_only)
        return ok
    for j in range(restarts):
        v=[torch.nn.Parameter((z.clone() if j==0 else torch.randn(z.shape,dtype=dtype,device=dev,generator=gen)/math.sqrt(z.shape[0]*z.shape[1]))*m) for z,m in zip(init,masks)]
        if audit(v):break
        if not steps:continue
        opt=torch.optim.LBFGS(v,lr=.8,max_iter=steps,tolerance_grad=1e-14,tolerance_change=1e-16,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad();a=tuple(z*m for z,m in zip(v,masks));loss=sum(((_expect(a,w)-t).abs()/s).square() for w,t,s in zip(ws,target,scales))
            if not torch.isfinite(loss):return loss
            loss.backward();return loss
        try:opt.step(closure)
        except RuntimeError:continue  # failed candidate never accepted without audit
        if audit(v):break
    if best is None:raise ValueError('no nonzero finite candidate')
    return best


@torch.no_grad()
def contract_fit(fit,operators,*,include_audits=False):
    """Execute a previously audited plan at the selected per-observable precision.

    Use the same operators/chart as the audit. New geometry/operators need a
    new audit. This does not certify changed or out-of-distribution operators.
    """
    if not fit.feasible:raise ValueError('cannot execute infeasible fit')
    out={}
    for name,p in fit.contraction_precision.items():
        if name in fit.audit_only and not include_audits:continue
        w=_operator(operators[name]);c=any(z.is_complex() for z in (*fit.cores,*w))
        dt=(torch.complex64 if p=='float32' else torch.complex128) if c else (torch.float32 if p=='float32' else torch.float64)
        a=tuple(z.to(dt) for z in fit.cores);w=tuple(z.to(device=a[0].device,dtype=dt) for z in w)
        out[name]=_expect(a,w)
    return out


def search_resources(charts,targets,*,rank_caps=(1,2,4),precisions=('float32','float64'),weights=(1.,1.,1.,.01,.001),steps=100,restarts=3,max_candidates=128,predictor=None):
    """Finite search across aligned charts, per-bond caps and precisions.

    Layout charts are discrete exact-sector alternatives, not truncated across
    charge blocks. Predictor prioritizes candidates; never certifies accuracy.
    """
    from itertools import islice
    if not rank_caps or any(not isinstance(k,int) or k<1 for k in rank_caps) or max_candidates<1:raise ValueError('invalid search controls')
    charts=tuple(charts);targets=tuple(targets)
    if not charts or len({c.name for c in charts})!=len(charts) or not precisions:raise ValueError('unique nonempty charts and precisions required')
    tasks=[]
    for c in charts:
        a,_=_validate(c,targets)
        choices=[sorted({min(k,z.shape[-1]) for k in rank_caps}) for z in a[:-1]]
        if c.layout is not None:
            ranks=tuple(z.shape[-1] for z in a[:-1]);configs=[ranks] if max(ranks)<=max(rank_caps) else []
        else:
            # Include uniform low/high candidates before bounded Cartesian grid.
            configs=list(dict.fromkeys([tuple(min(k,z.shape[-1]) for z in a[:-1]) for k in sorted(set(rank_caps))]+list(islice(product(*choices),max_candidates))))
        for cap in configs:
            for p in precisions:tasks.append((c,cap,p))
    def priority(t):
        c,r,p=t;return (sum(r),c.interaction_order,32 if p=='float32' else 64,c.name,r)
    tasks.sort(key=priority if predictor is None else lambda t:(float(predictor(t[0],t[1],t[2])),priority(t)))
    evaluated=[]
    for c,r,p in tasks[:max_candidates]:
        try:evaluated.append(fit_cores(c,targets,caps=r,precision=p,steps=steps,restarts=restarts,weights=weights))
        except ValueError as e:
            if str(e)!='no nonzero finite candidate':raise
    feasible=[q for q in evaluated if q.feasible]
    if not feasible:raise ValueError('no audited feasible candidate within search budget')
    return min(feasible,key=lambda q:(q.objective,max(q.errors.values()),q.chart,q.ranks)),tuple(evaluated)



def order_charts(base, operator_families, full_targets):
    """Construct audited interaction-order charts from supplied actual MPO expansions.

    operator_families maps k -> {name: truncated MPO}, with common names and
    physically defined body order. base.operators contains full operators.
    A truncated observable and its full-operator audit must BOTH match the
    same reference value. Full audits are excluded from online work proxy.
    No automatic many-body expansion or arbitrary topology synthesis.
    """
    from dataclasses import replace
    targets=tuple(full_targets);names={t.name for t in targets};prefix='full::'
    if not operator_families or any(t.name.startswith(prefix) for t in targets):raise ValueError('invalid order family')
    full={prefix+k:base.operators[k] for k in names}
    extra=tuple(Target(prefix+t.name,t.value,t.tolerance) for t in targets)
    charts=[]
    for k,ops in sorted(operator_families.items()):
        if not isinstance(k,int) or k<1 or set(ops)!=names:raise ValueError('invalid order operators')
        charts.append(replace(base,name=f'{base.name}/order{k}',operators={**ops,**full},interaction_order=k,audit_only=tuple(full)))
    return tuple(charts),targets+extra

class ResourcePredictor:
    """Group-calibrated ridge predictor of log1p max normalized observable error.

    Features are caller-supplied and must have common meaning across families.
    Used for prioritization only; not a transferable accuracy guarantee.
    """
    def __init__(self,ridge=1e-3):self.ridge=ridge
    def fit(self,x,y,groups,calibration_groups):
        x=torch.as_tensor(x,dtype=torch.float64);y=torch.as_tensor(y,dtype=x.dtype);g=list(groups);cg=set(calibration_groups)
        if x.ndim!=2 or y.shape!=(len(x),) or len(g)!=len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all() or (y<0).any() or self.ridge<=0:raise ValueError('invalid training set')
        train=torch.tensor([k not in cg for k in g]);cal=~train
        if not train.any() or not cal.any():raise ValueError('disjoint train/calibration groups required')
        self.mu=x[train].mean(0);self.sd=x[train].std(0,unbiased=False).clamp_min(1e-8);a=self._design(x);b=a[train];v=y.log1p();self.beta=torch.linalg.solve(b.T@b+self.ridge*torch.eye(b.shape[1],dtype=b.dtype),b.T@v[train]);self.margin=float((v[cal]-a[cal]@self.beta).max().clamp_min(0));return self
    def _design(self,x):return torch.cat((torch.ones_like(x[:,:1]),(x-self.mu)/self.sd),1)
    def predict(self,x):
        a=self._design(torch.as_tensor(x,dtype=torch.float64));return (a@self.beta+self.margin).clamp_min(0).expm1()


def conservative_energy(positions,energies,scores,*,create_graph=False):
    """Smooth fixed-chart scalar energies; include all gate derivatives in force.

    scores return promotion coordinate in [0,1] (clamped C2); one per boundary.
    No discontinuous chart/rank reselection inside the evaluation.
    """
    if not energies or len(scores)!=len(energies)-1:raise ValueError('one score per boundary')
    with torch.enable_grad():
        x=positions if positions.requires_grad else positions.detach().requires_grad_(True);remain=x.new_ones(());w=[]
        for s in scores:
            u=s(x)
            if u.ndim or not torch.isfinite(u):raise ValueError('finite scalar score required')
            u=u.clamp(0,1);g=u**3*(10-15*u+6*u*u);w.append(remain*(1-g));remain=remain*g
        w=torch.stack([*w,remain]);e=torch.stack([f(x) for f in energies])
        if e.shape!=w.shape or not torch.isfinite(e).all():raise ValueError('finite scalar energies required')
        total=(w*e).sum();force=-torch.autograd.grad(total+x.sum()*0,x,create_graph=create_graph,retain_graph=True)[0]
        return total,force,w
