"""Independent observable support; optional union for energy-consistent charts."""
from .adaptive_complex import AdaptiveComplex
from .physical_filtration import superlevel

def observable_complexes(nsites,scores,thresholds,*,max_faces=100000):
    if not scores or set(scores)!=set(thresholds):raise ValueError("observable thresholds must match scores")
    return {o:AdaptiveComplex.build(nsites,superlevel(s,thresholds[o]),max_faces=max_faces) for o,s in scores.items()}

def union_complex(complexes,*,max_faces=100000):
    cs=tuple(complexes.values())
    if not cs or len({c.nsites for c in cs})!=1:raise ValueError("common nonempty site space required")
    return AdaptiveComplex.build(cs[0].nsites,set().union(*(c.active for c in cs)),max_faces=max_faces)
