"""Dimensionless multimodal superlevel scores with explicit normalization."""
import math
from .adaptive_complex import canonical

def physical_scores(descriptors,scales,*,mode="any"):
    if not scales or mode not in ("any","all") or any(not math.isfinite(v) or v<=0 for v in scales.values()):
        raise ValueError("positive finite scales and any/all mode required")
    out={}
    for cell,fields in descriptors.items():
        if not all(k in fields for k in scales):raise ValueError("missing physical modality")
        q=[abs(float(fields[k]))/v for k,v in scales.items()]
        if not all(math.isfinite(x) for x in q):raise ValueError("nonfinite descriptor")
        out[canonical(cell)]=(max if mode=="any" else min)(q)
    return out

def superlevel(scores,threshold=1.):
    if not math.isfinite(threshold) or any(not math.isfinite(v) or v<0 for v in scores.values()):
        raise ValueError("invalid superlevel values")
    return frozenset(canonical(c) for c,v in scores.items() if v>=threshold)
