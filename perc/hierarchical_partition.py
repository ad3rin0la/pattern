"""Deterministic correlation-guided disjoint tree for GlobalComplex."""
import numpy as np
from .global_complex import Cluster,GlobalComplex

def correlation_hierarchy(affinity,*,leaf_size=1):
    a=np.asarray(affinity,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not len(a) or not np.isfinite(a).all() or (a<0).any() or not np.allclose(a,a.T) or leaf_size<1:
        raise ValueError("finite symmetric nonnegative affinity required")
    nodes=[Cluster((i,)) for i in range(len(a))]
    # Average linkage; dense reference planner, not a scalable sparse clustering kernel.
    while len(nodes)>1:
        i,j=max(((i,j) for i in range(len(nodes)) for j in range(i+1,len(nodes))),
                key=lambda p:(float(a[np.ix_(nodes[p[0]].sites,nodes[p[1]].sites)].mean()),-p[0],-p[1]))
        x,y=nodes[i],nodes[j];sites=tuple(sorted(x.sites+y.sites))
        c=Cluster(sites,() if len(sites)<=leaf_size else (x,y))
        nodes=[n for k,n in enumerate(nodes) if k not in (i,j)]+[c]
    return GlobalComplex(nodes[0],len(a))
