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
