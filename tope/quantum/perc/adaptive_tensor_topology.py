"""Operator-tail rank planning and audited topology choice (no DMRG rewiring)."""
import math
import numpy as np

def schmidt_rank(matrix,tolerance,*,cap=None):
    a=np.asarray(matrix)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all() or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid operator or tolerance")
    s=np.linalg.svd(a,compute_uv=False)
    if cap is not None and (not isinstance(cap,int) or cap<0):raise ValueError("invalid rank cap")
    limit=len(s) if cap is None else min(cap,len(s))
    for r in range(limit+1):
        tail=float(np.linalg.norm(s[r:]))
        if tail<=tolerance:return r,tail,True
    return limit,float(np.linalg.norm(s[limit:])),False

def choose_tensor_topology(candidates,evaluate,tolerances):
    """evaluate(tree) -> (cost, {observable: measured absolute error}).
    Caller supplies an independent operator/state audit, not a heuristic score."""
    if not tolerances or any(not math.isfinite(t) or t<0 for t in tolerances.values()):
        raise ValueError("invalid tolerances")
    feasible=[]
    for i,tree in enumerate(candidates):
        cost,errors=evaluate(tree)
        if math.isfinite(cost) and cost>=0 and all(k in errors and math.isfinite(errors[k]) and 0<=errors[k]<=t for k,t in tolerances.items()):
            feasible.append((cost,i,tree,errors))
    if not feasible:raise RuntimeError("no audited tensor topology meets tolerance")
    cost,_,tree,errors=min(feasible,key=lambda x:x[:2])
    return tree,cost,errors
