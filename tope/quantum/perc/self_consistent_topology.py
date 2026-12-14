"""Outer solve/refine loop with explicit independent audit and stability checks."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class TopologyResult:
    complex: object
    state: object
    converged: bool
    history: tuple
    reason: str

def self_consistent_topology(initial,solve,propose,audit,*,max_iterations=20,state_tol=1e-8,stable_steps=2):
    """solve(complex)->state; propose(complex,state)->complex;
    audit(complex,state)->(physical_residual, observable_audit_passed).
    No universal convergence claim. Cycle or failed audit is reported."""
    if max_iterations<1 or stable_steps<1 or not math.isfinite(state_tol) or state_tol<0:
        raise ValueError("invalid iteration controls")
    c=initial;history=[];seen=set();stable=0
    for _ in range(max_iterations):
        state=solve(c)
        residual,passed=audit(c,state)
        if not math.isfinite(residual) or residual<0:raise ValueError("invalid physical residual")
        nxt=propose(c,state)
        if nxt.nsites!=c.nsites:raise ValueError("site space changed")
        same=nxt.active==c.active
        history.append((len(c.active),float(residual),bool(passed),same))
        if same:
            stable=stable+1 if passed and residual<=state_tol else 0
            if stable>=stable_steps:return TopologyResult(c,state,True,tuple(history),"audited stable")
        else:
            stable=0;seen.add(c.active)
            if nxt.active in seen:return TopologyResult(c,state,False,tuple(history),"topology cycle")
        if len(history)<max_iterations:c=nxt
    return TopologyResult(c,state,False,tuple(history),"iteration limit")


@dataclass(frozen=True)
class EnergeticSheafResult:
    representation: object
    state: object
    converged: bool
    history: tuple
    reason: str

def self_consistent_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,*,max_iterations=30,max_candidates=32,state_tol=1e-7,representation_tol=1e-7,stable_steps=2,feedback=.5,cost=None,physical_evaluate=None,snapshot_solver=None,reject_inner_exceptions=()):
    """Joint learned sheaf solve/refine loop.

    candidates(current_resolution, accepted_or_trial_state) yields
    (Resolution, stalk_dims, latent_rank) tuples. describe(res,dims,feedback)
    supplies physical descriptors, sources(snapshot) supplies loads, and
    audit(snapshot,state) returns independent physical/topological errors.
    Each candidate regenerates T,G,weights from the same frozen model,
    solves the actual variational energy, and is independently audited.
    The selected physical stalks feed the next descriptor evaluation.
    No online learning on audit labels. Fixed point uses common cell
    coordinates; changing coordinate charts require caller transport.
    """
    import numpy as np
    from .topology_refinement import EnergeticSheafRepresentation
    from itertools import islice
    if max_iterations<1 or max_candidates<1 or stable_steps<1 or not 0<feedback<=1 or min(state_tol,representation_tol)<0 or not all(math.isfinite(v) and v>=0 for v in (state_tol,representation_tol,*tolerances.values())) or not (set(tolerances)-{"solver_residual","chain_defect"}):raise ValueError("independent physical or topological tolerance required")
    current=initial;context={};previous=None;history=[];stable=0;seen=set()
    def key(r):
        a=r.resolution
        return (tuple(sorted(a.complex.active)),a.order,a.rank,a.spatial_level,a.precision,a.fidelity,repr(a.tree),tuple(sorted(r.stalk_dims.items())),r.latent_rank)
    def delta(a,b):
        if key(a)!=key(b):return math.inf
        vals=[np.linalg.norm(v-b.metrics[k])/max(1.,np.linalg.norm(v)) for k,v in a.metrics.items()]
        vals += [np.linalg.norm(v-b.restrictions[k])/max(1.,np.linalg.norm(v)) for k,v in a.restrictions.items()]
        vals += [abs(v-b.weights[k])/max(1.,abs(v)) for k,v in a.weights.items()]
        return float(max(vals,default=0.))
    last=None;state=None;previous_state=None
    for step in range(max_iterations):
        best=None;rows=[]
        proposals=tuple(islice(candidates(current,context),max_candidates+1))
        if len(proposals)>max_candidates:raise ValueError("candidate budget exceeded")
        for i,(res,dims,rank) in enumerate(proposals):
            if res.complex.nsites!=initial.complex.nsites:raise ValueError("physical site space changed")
            physical=None if physical_evaluate is None else physical_evaluate(res,context)
            descriptors=describe(res,dims,context) if physical_evaluate is None else describe(res,dims,context,physical)
            rep=EnergeticSheafRepresentation.predict(model,res,descriptors,dims,latent_rank=rank)
            try:s=rep.solve(sources(rep)) if snapshot_solver is None else snapshot_solver(rep,sources(rep),context)
            except reject_inner_exceptions as exc:
                rows.append(dict(key=key(rep),accepted=False,reason=str(exc)));continue
            if physical_evaluate is not None:s["physical"]=physical
            errors=dict(audit(rep,s))
            if not errors:raise ValueError("independent audit cannot be empty")
            if "solver_residual" in errors or "chain_defect" in errors:raise ValueError("reserved audit keys")
            errors["solver_residual"]=s["residual"]
            d=rep.sheaf().dual_chain.validate()
            errors["chain_defect"]=max((v["absolute"] for v in d.values()),default=0.)
            ok=bool(s.get("inner_converged",True)) and all(k in errors and math.isfinite(errors[k]) and 0<=errors[k]<=t for k,t in tolerances.items())
            # A work proxy by default; measured cost callback may override.
            c=float(cost(rep,s) if cost else s["stiffness"].nnz)
            if not math.isfinite(c) or c<0:raise ValueError("invalid candidate cost")
            violation=sum(max(0.,errors.get(k,math.inf)/max(t,1e-30)-1) if math.isfinite(errors.get(k,math.inf)) and errors.get(k,0.)>=0 else math.inf for k,t in tolerances.items())
            score=(not ok,violation,c,i)
            rows.append(dict(key=key(rep),errors=errors,cost=c,accepted=ok))
            if best is None or score<best[0]:best=(score,rep,s,ok)
        if best is None:
            if rows:
                history.append(dict(step=step,selected=None,audited=False,candidates=rows))
                return EnergeticSheafResult(last,state,False,tuple(history),"all candidate stationary solves rejected")
            raise ValueError("no candidate representation")
        _,rep,state,ok=best;last=rep
        change=delta(rep,previous) if previous is not None else math.inf
        old=state["stalks"]
        state_change=math.inf if set(old)!=set(context) or any(old[k].shape!=context[k].shape for k in old) else max((float(np.linalg.norm(v-context[k])/max(1.,np.linalg.norm(v))) for k,v in old.items()),default=0.)
        if "electronic_wavefunction" in state:
            if previous_state is None or "electronic_wavefunction" not in previous_state or previous_state["electronic_wavefunction"].shape!=state["electronic_wavefunction"].shape:
                state_change=math.inf
            else:
                v=state["electronic_wavefunction"];u=previous_state["electronic_wavefunction"]
                state_change=max(state_change,float(np.sqrt(max(0.,1.-min(1.,abs(np.vdot(u,v))**2)))))
        if "electronic_tensor_model" in state:
            from .compression.variational_response import tensor_tree_overlap
            a=state["electronic_tensor_model"];b=None if previous_state is None else previous_state.get("electronic_tensor_model")
            if b is None or a.tree!=b.tree:state_change=math.inf
            else:state_change=max(state_change,float(np.sqrt(max(0.,1.-min(1.,tensor_tree_overlap(a,b)**2)))))
        stable=stable+1 if ok and change<=representation_tol and state_change<=state_tol else 0
        history.append(dict(step=step,selected=key(rep),audited=ok,state_change=state_change,representation_change=change,candidates=rows))
        if stable>=stable_steps:return EnergeticSheafResult(rep,state,True,tuple(history),"audited joint fixed point")
        if previous is not None and key(previous)!=key(rep):
            seen.add(key(previous))
            if key(rep) in seen:return EnergeticSheafResult(rep,state,False,tuple(history),"representation cycle")
        context={k:(1-feedback)*context[k]+feedback*v if k in context and context[k].shape==v.shape else v.copy() for k,v in old.items()}
        current=rep.resolution;previous=rep;previous_state=state
    return EnergeticSheafResult(last,state,False,tuple(history),"iteration limit or independent audit failed")
