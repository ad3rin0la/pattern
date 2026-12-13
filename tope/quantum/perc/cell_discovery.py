"""Bounded connected candidate expansion, not an exhaustive screening bound."""
from .adaptive_complex import canonical

def connected_candidates(nsites,pairs,*,max_order=4,max_candidates=10000,seeds=()):
    if nsites<1 or max_order<1 or max_candidates<nsites:
        raise ValueError("invalid discovery controls")
    adj=[set() for _ in range(nsites)]
    for p in pairs:
        c=canonical(p)
        if len(c)!=2 or c[-1]>=nsites:raise ValueError("invalid pair")
        i,j=c;adj[i].add(j);adj[j].add(i)
    seen={(i,) for i in range(nsites)}
    for seed in seeds:
        c=canonical(seed)
        if c[-1]>=nsites or len(c)>max_order:raise ValueError("invalid seed")
        seen.add(c)
        if len(seen)>max_candidates:raise ValueError("candidate budget exceeded")
    frontier=set(seen)
    while frontier:
        nxt=set()
        for c in sorted(frontier):
            if len(c)>=max_order:continue
            for j in set.union(*(adj[i] for i in c))-set(c):
                s=tuple(sorted(c+(j,)))
                if s not in seen:
                    nxt.add(s);seen.add(s)
                    if len(seen)>max_candidates:raise ValueError("candidate budget exceeded")
        frontier=nxt
    return tuple(sorted(seen,key=lambda c:(len(c),c)))
