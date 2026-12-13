"""Native SCET integration for finite molecular systems (eV, angstrom).

Fragment charts use isolated-subset native references, not counterpoise.
A frozen chart is a potential; pointwise adaptive selection is not MD.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import torch
from .adaptive_complex import AdaptiveComplex,canonical,faces
from .cell_discovery import connected_candidates
from .self_consistent_topology import self_consistent_topology
from .compression.smooth_resolution import Resolution,SmoothResolution,Transition

def device_pairs(R,cutoff,*,block=256,max_edges=100000):
    """Bounded-memory torch pair discovery; O(N^2) work, no dense N^2 storage."""
    if R.ndim!=2 or R.shape[1]!=3 or not len(R) or not R.is_floating_point() or not torch.isfinite(R).all() or not math.isfinite(cutoff) or cutoff<=0 or block<1 or max_edges<0:
        raise ValueError("invalid pair discovery")
    x=R.detach();n=len(x);out=[];count=0
    for i in range(0,n,block):
        for j in range(i,n,block):
            d=(x[i:i+block,None,:]-x[None,j:j+block,:]).square().sum(-1)
            a,b=torch.where(d<=cutoff**2)
            a=a+i;b=b+j;keep=a<b;a=a[keep];b=b[keep]
            count+=len(a)
            if count>max_edges:raise ValueError("edge budget exceeded")
            out.append(torch.stack((a,b),dim=1))
    return torch.cat(out,dim=0)

@dataclass(frozen=True)
class FragmentChart:
    groups: tuple
    complex: AdaptiveComplex
    method: str="rhf"

    def __post_init__(self):
        if len(self.groups)!=self.complex.nsites or not all(self.groups) or sorted(i for g in self.groups for i in g)!=list(range(sum(map(len,self.groups)))):
            raise ValueError("fragment partition must match complex")
        if self.method not in ("rhf","rks","dmrg"):
            raise ValueError("native closed-shell fragment method required")

    def evaluate(self,solver,z,R,*,forces=True,fragment_charges=None,subset_options=None,options=None,cache=None,max_subsets=1000):
        """Exact Mobius coefficients on active support; cache is geometry-local."""
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
        if len(z)!=sum(map(len,self.groups)) or R.shape!=(len(z),3):raise ValueError("chart atom count mismatch")
        if max_subsets<1:raise ValueError("positive subset budget required")
        q=(0,)*len(self.groups) if fragment_charges is None else tuple(fragment_charges)
        if len(q)!=len(self.groups) or any(int(v)!=v for v in q):raise ValueError("integer fragment charges required")
        kw=dict(options or {})
        forbidden={"charge","spin","forces","method","shells","mm_positions","mm_charges","fixed_pivots","sites","alpha"}
        if forbidden&set(kw):raise ValueError("use subset-specific options for atom/basis indexed data; no embedding in fragment chart")
        # Private caller cache must correspond to same geometry, method, options and force convention.
        cache={} if cache is None else cache
        if len(set(cache)|set(self.complex.closure))>max_subsets:raise ValueError("subset solve budget exceeded")
        increments={}
        for c in sorted(self.complex.closure,key=lambda s:(len(s),s)):
            if c not in cache:
                ids=sorted(i for j in c for i in self.groups[j]);extra={} if subset_options is None else dict(subset_options(c))
                if {"charge","spin","forces","method","mm_positions","mm_charges","sites","alpha"}&set(extra):raise ValueError("invalid subset options")
                result=solver.solve(z[ids],R[ids],method=self.method,charge=sum(q[j] for j in c),spin=0,forces=forces,**{**kw,**extra})
                e=torch.as_tensor(result.energy,dtype=R.dtype,device=R.device)
                f=torch.zeros_like(R)
                if forces:
                    if result.forces is None:raise RuntimeError("native subset force unavailable")
                    f[ids]=result.forces.to(f)
                if e.ndim or not torch.isfinite(e) or not torch.isfinite(f).all():raise RuntimeError("nonfinite subset")
                cache[c]=(e,f)
            e,f=cache[c]
            for s in faces(c):
                if s==c:continue
                de,df=increments[s];e=e-de;f=f-df
            increments[c]=(e,f)
        energy=sum((increments[c][0] for c in sorted(self.complex.active)),R.new_zeros(()))
        force=sum((increments[c][1] for c in sorted(self.complex.active)),torch.zeros_like(R))
        return energy,force if forces else None,increments

def plan_native_fragments(solver,z,R,*,groups,charge=0,spin=0,fragment_charges=None,forces=True,
                          method="rhf",cutoff=5.,max_order=3,max_candidates=1000,max_subsets=1000,
                          seeds=(),batch=4,energy_tol=.01,force_tol=.02,options=None,
                          subset_options=None,full_options=None,correlation=None):
    """Prospective connected support with independent full-native point audit.

    Cheap geometric/correlation edges propose cells; evaluated lower-order
    increments prioritize supersets. No exhaustive subset enumeration unless
    needed by the chosen support. Full reference is evaluated once for audit.
    Returns chart, numerical state, and an explicit success flag.
    """
    if spin or batch<1 or max_order<1 or max_candidates<1 or not all(math.isfinite(t) and t>=0 for t in (energy_tol,force_tol)):
        raise ValueError("invalid native SCET controls")
    z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
    groups=tuple(tuple(g) for g in groups);n=len(groups)
    seeds=tuple(canonical(s) for s in seeds)
    initial=AdaptiveComplex.build(n)
    first=FragmentChart(groups,initial,method)
    q=(0,)*n if fragment_charges is None else tuple(fragment_charges)
    if len(q)!=n or sum(q)!=charge or any(int(v)!=v for v in q):raise ValueError("fragment charge sum mismatch")
    centers=torch.stack([R[list(g)].mean(0) for g in groups])
    pairs=device_pairs(centers,cutoff,max_edges=max_candidates).cpu().tolist()
    if correlation is not None:
        a=torch.as_tensor(correlation,device=R.device)
        if a.shape!=(n,n) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):raise ValueError("invalid correlation matrix")
        # Explicit nonzero supplied affinities may introduce nonlocal pairs.
        i,j=torch.where(torch.triu(a,diagonal=1)>0)
        if len(i)>max_candidates:raise ValueError("correlation edge budget exceeded")
        pairs.extend(torch.stack((i,j),1).cpu().tolist())
    candidates=connected_candidates(n,pairs,max_order=max_order,max_candidates=max_candidates,seeds=seeds)
    kw=dict(options or {})
    # Full system options can supply a full atom-specific basis separately.
    full=solver.solve(z,R,method=method,charge=charge,spin=0,forces=forces,**{**kw,**dict(full_options or {})})
    cache={}
    def evaluate(c):
        return FragmentChart(groups,c,method).evaluate(solver,z,R,forces=forces,fragment_charges=q,
                    subset_options=subset_options,options=kw,cache=cache,max_subsets=max_subsets)
    def errors(state):
        e,f,_=state
        de=float((e-full.energy.to(e)).abs())
        df=float((f-full.forces.to(f)).norm()) if forces else 0.
        return de,df
    def audit(c,state):
        de,df=errors(state)
        return max(de,df),de<=energy_tol and (not forces or df<=force_tol)
    def propose(c,state):
        if audit(c,state)[1]:return c
        remaining=set(candidates)-c.active
        inc=state[2]
        def priority(s):
            lower=[max(float(inc[t][0].abs())/max(energy_tol,1e-30),
                       float(inc[t][1].norm())/max(force_tol,1e-30) if forces else 0.)
                   for t in combinations(s,len(s)-1) if t in inc and len(t)>1]
            dist=float(torch.pdist(centers[list(s)]).max())
            return (len(s),-max(lower,default=0.),dist,s)
        add=[]
        for s in sorted(remaining,key=priority):
            if len(s)>2 and not any(t in c.active for t in combinations(s,len(s)-1)) and s not in seeds:continue
            trial=c.refine(add=add+[s],max_faces=max(100000,max_subsets))
            if len(trial.closure|set(cache))<=max_subsets:add.append(s)
            if len(add)>=batch:break
        return c.refine(add=add) if add else c
    result=self_consistent_topology(first.complex,evaluate,propose,audit,max_iterations=len(candidates)+1,
                          state_tol=max(energy_tol,force_tol if forces else 0.),stable_steps=1)
    de,df=errors(result.state)
    info=dict(converged=result.converged,reason=result.reason,energy_error_eV=de,
              force_error_eV_A=df if forces else None,subset_solves=len(cache),
              reference_solves=1,candidate_count=len(candidates),active_count=len(result.complex.active),
              active_cells=sorted(result.complex.active),history=result.history,
              reference="full native "+method+"; no counterpoise",pointwise_only=True)
    return FragmentChart(groups,result.complex,method),result.state,info

def solver_resolution(solver,z,*,name,method,order,rank,spatial_level=0,complex=None,charge=0,spin=0,energy_offset=0.,options=None):
    """Bind existing native or trained solver to a fixed conservative chart.

    order/rank describe the actual supplied solver settings, not automatic
    caps. Explicit cell masks are supported for local multimodal models only.
    """
    if not math.isfinite(energy_offset):raise ValueError("finite energy offset required")
    if method in ("scet","scet_policy","scet_fragment"):raise ValueError("nested adaptive dispatch is not a fixed chart")
    kw=dict(options or {})
    if complex is not None:
        if method!="multimodal" or solver.model is None or getattr(solver.model,"global_order",0):
            raise ValueError("explicit support requires local multimodal model")
        if complex.nsites!=len(z) or any(len(c)>solver.model.order for c in complex.active):raise ValueError("complex exceeds model support")
        if "cells" in kw:raise ValueError("duplicate cell specification")
        kw["cells"]=tuple(sorted(c for c in complex.active if len(c)>1))
    def evaluate(R):
        a=solver.solve(z,R,method=method,forces=True,charge=charge,spin=spin,**kw)
        if a.forces is None:raise RuntimeError("chart force unavailable")
        return a.energy+energy_offset,a.forces
    return Resolution(name,order,rank,spatial_level,evaluate)

def fragment_resolution(solver,z,chart,*,name,rank=1,spatial_level=0,**options):
    def evaluate(R):
        e,f,_=chart.evaluate(solver,z,R,forces=True,**options)
        return e,f
    return Resolution(name,max(map(len,chart.complex.active)),rank,spatial_level,evaluate)

def scet_policy(resolutions,scores,*,reference,energy_tol,force_tol):
    """Use existing conservative full-energy ladder, with mandatory reference audit."""
    if reference is None:raise ValueError("independent energy/force reference required")
    return SmoothResolution(resolutions,[Transition(score,lo,hi) for score,lo,hi in scores],
                            reference=reference,energy_tol=energy_tol,force_tol=force_tol)
