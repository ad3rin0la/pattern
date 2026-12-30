"""Nested frozen-core active-space projection of integral-column sources."""
from dataclasses import dataclass
import torch
from .direct_integrals import IntegralColumns,D

@dataclass(frozen=True)
class ActiveSpace:
    source:IntegralColumns
    active:tuple
    frozen:tuple
    virtual:tuple
    electrons:int


def project_active_space(source,electrons,active,frozen):
    """Freeze specified spatial orbitals doubly occupied; others empty.

    Exact restriction of the parent Hamiltonian, not an optimized active-space
    choice. Nested variational energies may only decrease when the newly
    activated orbitals were formerly fixed and the same spin is used.
    Integral columns are fetched lazily, never form a four-index array.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    n=source.n;active=tuple(active);frozen=tuple(frozen);allids=active+frozen
    if not active or len(set(allids))!=len(allids) or any(not isinstance(i,int) or not 0<=i<n for i in allids):raise ValueError('invalid orbital selection')
    N=electrons-2*len(frozen)
    if not 0<=N<=2*len(active):raise ValueError('invalid remaining electrons')
    def idx(i,j):a,b=max(i,j),min(i,j);return a*(a+1)//2+b
    # Only cache frozen-core-related integral columns during the shift.
    corecols={}
    def eri(i,j,k,l):
        key=idx(k,l)
        if key not in corecols:corecols[key]=torch.as_tensor(source.column(key),dtype=D)
        return corecols[key][idx(i,j)]
    e=float(source.constant)
    for i in frozen:
        e+=float(2*source.h[i,i])
        for j in frozen:e+=float(2*eri(i,i,j,j)-eri(i,j,j,i))
    h=source.h[list(active)][:,list(active)].clone()
    for a,i in enumerate(active):
        for b,j in enumerate(active):
            h[a,b]+=sum((2*eri(i,j,k,k)-eri(i,k,k,j) for k in frozen),0.)
    pairs=torch.tensor([idx(i,j) for a,i in enumerate(active) for j in active[:a+1]],dtype=torch.long)
    diag=source.diagonal[pairs].clone()
    def col(k):return torch.as_tensor(source.column(int(pairs[k])),dtype=D)[pairs]
    return ActiveSpace(IntegralColumns(h,diag,col,e),active,frozen,tuple(i for i in range(n) if i not in allids),N)
