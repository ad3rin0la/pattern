"""Geometry/correlation-ranked density channels with certified omission budget.

No squared MPO is retained. The two operator virtual legs are contracted at
leaves by NativeEnvironment and propagated as complementary environments.
The paired virtual dimensions still scale quadratically: not a full sparse
QC complementary operator algebra. Real spin-scalar electronic Hamiltonian.
"""
from dataclasses import dataclass
import math
import torch
from .direct_integrals import one_body_channels,round_mpo,pivoted_columns
from .native_wigner import DensitySquare,NativeSU2
from .su2_dmrg import _MPO,D


def channel_bound(L,electrons):
    """Bound ||(rho^2 - E(L^2))/2|| on a fixed-N sector.

    In the eigenbasis of L the two-body term is sum_{i<j} lambda_i lambda_j
    over occupied spin orbitals. N(N-1)/2 * max|lambda|^2 is rigorous;
    the sum of largest absolute pair products gives another bound.
    """
    v=torch.linalg.eigvalsh(L).abs().repeat_interleave(2)
    pair=torch.outer(v,v)[torch.triu_indices(len(v),len(v),1).unbind()]
    k=electrons*(electrons-1)//2
    return float(pair.sort(descending=True).values[:k].sum()) if k else 0.

@dataclass(frozen=True)
class RecursiveHamiltonian:
    density:object
    electrons:int
    positions:object=None
    correlation:object=None
    omission_budget:float=0.
    rounding_tol:float=1e-12
    max_rank:int|None=None
    max_total_elements:int=10_000_000
    def components(self):return iter(self.build_recursive()[0])
    def build_recursive(self):
        f=self.density;n=len(f.h);N=self.electrons
        if not f.converged:raise ValueError('unconverged integral factors')
        if not isinstance(N,int) or not 0<=N<=2*n or not math.isfinite(self.omission_budget) or self.omission_budget<0:raise ValueError('invalid sector or budget')
        x=torch.arange(n,dtype=D)[:,None] if self.positions is None else torch.as_tensor(self.positions,dtype=D)
        c=torch.zeros(n,n,dtype=D) if self.correlation is None else torch.as_tensor(self.correlation,dtype=D)
        if x.ndim!=2 or len(x)!=n or c.shape!=(n,n) or not torch.isfinite(x).all() or not torch.isfinite(c).all() or (c<0).any() or not torch.allclose(c,c.T):raise ValueError('invalid geometry/correlation metadata')
        d=torch.cdist(x,x);d/=max(float(d.max()),1e-15);c=c/max(float(c.max()),1e-15)
        rows=[]
        for i,L in enumerate(f.factors):
            a=L.abs();scale=max(float(a.sum()),1e-30);wire=float((a*d).sum())/scale;corr=float((a*c).sum())/scale
            bound=channel_bound(L,N)
            # High geometric cost and weak correlation are preferred for omission,
            # but feasibility uses operator-norm bound, not proxy or ML score.
            score=bound*(1+corr)/(1+wire)
            rows.append(dict(index=i,bound=bound,wire=wire,correlation=corr,score=score,omitted=False))
        dropped=0.
        for row in sorted(rows,key=lambda r:r['score']):
            if dropped+row['bound']<=self.omission_budget:
                dropped+=row['bound'];row['omitted']=True
        keep=[r['index'] for r in rows if not r['omitted']];h=f.h.clone();parts=[];err=0.;numel=0;square_elements=0
        def add(w,e,square=False):
            nonlocal numel,err,square_elements
            numel+=sum(a.numel() for a in w.cores);err+=e
            if numel>self.max_total_elements:raise ValueError('recursive MPO storage cap')
            if square:square_elements+=sum(a.shape[0]**2*a.shape[1]**2*a.shape[2]*a.shape[3] for a in w.cores)
            parts.append(DensitySquare(w) if square else w)
        for i in keep:h-=.5*f.factors[i]@f.factors[i]
        w,e=round_mpo(one_body_channels(h),self.rounding_tol,self.max_rank);add(w,e)
        for i in keep:
            L=f.factors[i];w,e=round_mpo(one_body_channels(L),self.rounding_tol,self.max_rank);b=2*float(torch.linalg.eigvalsh(L).abs().sum());add(w,e*(2*b+e)/2,True)
        if f.constant:
            a=[torch.eye(4,dtype=D)[None,None] for _ in range(n)];a[0]=a[0]*f.constant;add(_MPO(tuple(a)),0.)
        rep=dict(factors=len(rows),retained=len(keep),omitted=len(rows)-len(keep),omission_operator_bound=dropped,integral_operator_bound=2*n**4*f.residual_diagonal_max,rounding_operator_bound=err,stored_elements=numel,avoided_raw_square_elements=square_elements,channels=rows)
        return tuple(parts),rep

@dataclass(frozen=True)
class FrozenRecursive:
    parts:tuple
    diagnostics:dict
    def components(self):return iter(self.parts)
    def build_recursive(self):return self.parts,self.diagnostics


def native_integral_dmrg(source,positions,*,target,native_kernel,factor_tol=1e-9,omission_budget=0.,operator_options=None,**kwargs):
    """Native audited rank/topology search for recursive density channels.

    Screening bound is for the target particle-number sector only. Observables
    are audited against the best completed state of the screened H unless an
    independent audit_reference is passed. Energy bound != response guarantee.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    from .reduced_engine import adaptive_reduced_dmrg
    from .spin_tree import orbital_site
    f=pivoted_columns(source,tol=factor_tol);h=RecursiveHamiltonian(f,target[0],positions,kwargs.get('correlation'),omission_budget,**(operator_options or {}))
    frozen=FrozenRecursive(*h.build_recursive())
    return adaptive_reduced_dmrg(frozen,[orbital_site()]*source.n,positions,target=target,model_class=NativeSU2,backend='reduced',native_kernel=native_kernel,**kwargs)

@dataclass(frozen=True)
class JointResult:
    model:object
    energy:float
    errors:dict
    cost:dict
    records:tuple
    reference:dict


def joint_native_search(source,positions,*,target,native_kernel,budgets=(0.,),observables=None,tolerances=None,energy_tol=1e-6,audit_reference=None,resource_weights=(1.,.1,.1,.1,.01,.01),factor_tol=1e-9,operator_options=None,**options):
    """Bounded joint H/state search. Audit screened candidates on unscreened H.

    Geometry/topology/correlation/reduced coefficients/operator storage/work
    proxies have independent weights. Work counts Wigner jobs for a fresh
    Hamiltonian expectation; not FLOPs or measured solver time.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    from .reduced_engine import adaptive_reduced_dmrg
    from .spin_tree import orbital_site
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if set(obs)!=set(tol) or 'energy' in obs or len(resource_weights)!=6 or any(not math.isfinite(v) or v<0 for v in (energy_tol,*tol.values(),*resource_weights,*budgets)):raise ValueError('invalid joint controls')
    f=pivoted_columns(source,tol=factor_tol);sites=[orbital_site()]*source.n;cor=options.get('correlation');cells=options.get('cells',())
    def build(b):return FrozenRecursive(*RecursiveHamiltonian(f,target[0],positions,cor,b,**(operator_options or {})).build_recursive())
    full=build(0.);rows=[];best=None;ref=audit_reference
    for budget in sorted(set((0.,*budgets))):
        H=full if budget==0. else build(budget)
        r=adaptive_reduced_dmrg(H,sites,positions,target=target,model_class=NativeSU2,backend='reduced',native_kernel=native_kernel,observables=obs,tolerances=tol,energy_tol=energy_tol,**options)
        m=r.model;val={'energy':m.expectation(full),**{k:m.expectation(v) for k,v in obs.items()}}
        if ref is None:ref={'energy':r.reference_energy,**r.reference_observables}
        if set(ref)!=set(val) or any(not math.isfinite(float(v)) for v in ref.values()):raise ValueError('invalid full-operator reference')
        err={k:abs(v-ref[k]) for k,v in val.items()};accepted=err['energy']<=energy_tol+1e-12 and all(err[k]<=tol[k]+1e-12 for k in obs)
        res=m.resources(positions,cells,cor);ctx=m._contexts(m.prepare(H));start=native_kernel.jobs
        for e in ctx:e.value()
        cost={k:res[k] for k in ('reduced_parameters','geometry','topology','correlation')};cost['operator_elements']=H.diagnostics['stored_elements'];cost['contraction_jobs']=native_kernel.jobs-start
        score=sum(w*v for w,v in zip(resource_weights,cost.values()));rows.append(dict(budget=budget,retained=H.diagnostics['retained'],omission_operator_bound=H.diagnostics['omission_operator_bound'],errors=err,accepted=accepted,objective=score,cost=cost,screened_energy=r.energy,full_energy=val['energy']))
        if accepted and (best is None or score<best[0]):best=(score,m,val['energy'],err,cost)
    if best is None:raise ValueError('no joint candidate passed full-operator audit')
    return JointResult(*best[1:],tuple(rows),ref)
