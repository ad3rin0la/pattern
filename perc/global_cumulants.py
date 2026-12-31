"""Partition-lattice connected moments and subset-lattice energy increments."""
from math import factorial

def set_partitions(items):
    """Yield each unordered set partition exactly once."""
    items=tuple(items)
    if not items:yield ();return
    a=items[0]
    for p in set_partitions(items[1:]):
        yield ((a,),)+p
        for i,b in enumerate(p):yield p[:i]+((a,)+b,)+p[i+1:]

def connected_cumulant(sites,moment,*,max_order=8):
    """Joint cumulant for commuting scalar/tensor moments in common frames.

    moment(block) must return a broadcast-compatible moment; for quantum
    noncommuting observables the caller must define an ordering convention.
    """
    s=tuple(sites)
    if not 1<=len(s)<=max_order or len(set(s))!=len(s):raise ValueError("invalid cumulant order")
    out=0
    for p in set_partitions(s):
        term=(-1)**(len(p)-1)*factorial(len(p)-1)
        for b in p:term=term*moment(b)
        out=out+term
    return out

def mobius_increments(values):
    """Exact inclusion-exclusion of subset energies including empty set."""
    data={tuple(sorted(k)):v for k,v in values.items()}
    if () not in data:raise ValueError("empty reference required")
    out={}
    from itertools import combinations
    for c in sorted(data,key=lambda x:(len(x),x)):
        if len(set(c))!=len(c):raise ValueError("repeated sites")
        subs=[s for j in range(len(c)) for s in combinations(c,j)]
        if any(s not in out for s in subs):raise ValueError("subset closure required")
        out[c]=data[c]-sum(out[s] for s in subs)
    return out

def reconstruct(increments,sites):
    s=set(sites)
    return sum(v for c,v in increments.items() if set(c)<=s)
