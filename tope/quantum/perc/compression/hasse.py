"""Hasse-conditioned bounded tensor-network contraction.

The poset is built from explicitly supplied cells, not their exponential
simplicial closure. Edges connect maximal proper subsets. Each edge carries
an auxiliary index. No assumption that a Hasse graph is a tree.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import torch


@dataclass(frozen=True)
class Factor:
    tensor: torch.Tensor
    indices: tuple


def contract_network(factors,outputs=(),*,max_elements=10000000):
    """Greedy pair contraction with explicit live-index accounting.

    Indices shared by three or more factors are retained until the last use.
    Cost estimate caps the union of local axes before einsum. This is a
    reference planner, not an optimal treewidth algorithm.
    """
    work=list(factors);outputs=tuple(outputs);dims={};peak=1
    if not work or len(set(outputs))!=len(outputs): raise ValueError("invalid network")
    for f in work:
        if f.tensor.ndim!=len(f.indices) or len(set(f.indices))!=len(f.indices):
            raise ValueError("invalid factor indices")
        for k,d in zip(f.indices,f.tensor.shape):
            if k in dims and dims[k]!=d: raise ValueError("index dimensions disagree")
            dims[k]=d
    if not set(outputs)<=set(dims): raise ValueError("unknown output index")
    while len(work)>1:
        i,j=min(combinations(range(len(work)),2),key=lambda p: math.prod(dims[k] for k in set(work[p[0]].indices)|set(work[p[1]].indices)))
        a,b=work[i],work[j]
        union=tuple(dict.fromkeys(a.indices+b.indices))
        live=set(outputs)
        for k,f in enumerate(work):
            if k not in (i,j):live.update(f.indices)
        keep=tuple(k for k in union if k in live)
        size=math.prod(dims[k] for k in union);peak=max(peak,size)
        if size>max_elements or len(union)>52:raise ValueError("contraction intermediate exceeds cap")
        ids={k:i for i,k in enumerate(union)}
        t=torch.einsum(a.tensor,[ids[k] for k in a.indices],b.tensor,[ids[k] for k in b.indices],[ids[k] for k in keep])
        work=[f for k,f in enumerate(work) if k not in (i,j)]+[Factor(t,keep)]
    a=work[0];ids={k:i for i,k in enumerate(a.indices)}
    if a.tensor.numel()>max_elements or len(ids)>52: raise ValueError("contraction cap exceeded")
    t=torch.einsum(a.tensor,list(range(len(ids))),[ids[k] for k in outputs])
    return t,{"peak_union_elements":max(peak,a.tensor.numel())}


class HasseNetwork:
    def __init__(self,cells):
        self.cells=tuple(sorted(set(tuple(sorted(set(c))) for c in cells),key=lambda c:(len(c),c)))
        if not self.cells or not all(self.cells): raise ValueError("empty cell")
        sets=[set(c) for c in self.cells];edges=[]
        for j,large in enumerate(sets):
            maximal=[]
            for i in range(j-1,-1,-1):
                small=sets[i]
                if small<large and not any(small<=sets[k] for k in maximal): maximal.append(i)
            edges.extend((i,j) for i in maximal)
        self.edges=tuple(sorted(edges))

    def indices(self,i):
        return tuple(e for e in self.edges if i in e)

    def contract(self,node_tensors,*,max_elements=10000000):
        """One tensor per cell with axes ordered by incident cover edges."""
        if len(node_tensors)!=len(self.cells): raise ValueError("one tensor per cell required")
        return contract_network([Factor(a,self.indices(i)) for i,a in enumerate(node_tensors)],max_elements=max_elements)
