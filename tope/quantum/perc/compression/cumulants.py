"""Direct arbitrary-order observables and sparse connected two-body cumulants."""
from itertools import combinations
from ..mps_solver import ProductTerm,fermion_string,expectation


def rdm_element(psi,p,q):
    """<a†p1 ... a†pk a_qk ... a_q1>; no full RDM is allocated."""
    p,q=tuple(p),tuple(q)
    if len(p)!=len(q): raise ValueError("creation and annihilation counts differ")
    if len(set(p))<len(p) or len(set(q))<len(q): return psi[0].new_zeros(())
    f=[(i,True) for i in p]+[(i,False) for i in reversed(q)]
    return expectation(psi,[ProductTerm(1.,fermion_string(len(psi),f,dtype=psi[0].dtype,device=psi[0].device))])


def observable(psi,terms):
    """Contract sparse arbitrary-order monomials directly, no explicit RDM."""
    return sum((c*rdm_element(psi,p,q) for c,p,q in terms),psi[0].new_zeros(()))


def cumulant2(psi,p,q,r,s,*,one=None):
    def g(a,b): return rdm_element(psi,(a,),(b,)) if one is None else one[a,b]
    return rdm_element(psi,(p,q),(r,s))-g(p,r)*g(q,s)+g(p,s)*g(q,r)


def sparse_cumulant2(psi,pair_blocks,*,threshold=1e-8,one=None):
    """Only requested pair-of-pairs entries; no implied N-representability."""
    if threshold<0: raise ValueError("negative threshold")
    out={}
    for p,q,r,s in pair_blocks:
        v=cumulant2(psi,p,q,r,s,one=one)
        if abs(v)>threshold: out[(p,q,r,s)]=v
    return out
