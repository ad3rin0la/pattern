"""Explicit omitted-cell accounting; unknown tail is never treated as zero."""
from dataclasses import dataclass
import math
from .adaptive_complex import canonical

@dataclass(frozen=True)
class ErrorAudit:
    bounds: dict
    passed: bool
    missing: tuple

def audit_omission(candidates,active,bounds,tolerances,*,tail_bounds=None):
    if not tolerances or any(not math.isfinite(v) or v<0 for v in tolerances.values()):
        raise ValueError("invalid tolerances")
    omitted={canonical(c) for c in candidates}-{canonical(c) for c in active}
    total={};missing=[]
    for o in tolerances:
        tail=None if tail_bounds is None else tail_bounds.get(o)
        if tail is None or not math.isfinite(tail) or tail<0:
            missing.append((o,"outside_candidates"));tail=math.inf
        val=tail
        for c in sorted(omitted):
            v=bounds.get(c,{}).get(o)
            if v is None or not math.isfinite(v) or v<0:
                missing.append((o,c));v=math.inf
            val+=v
        total[o]=val
    return ErrorAudit(total,not missing and all(total[o]<=t for o,t in tolerances.items()),tuple(missing))
