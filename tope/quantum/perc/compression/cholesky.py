"""Integral-direct pivoted Cholesky and factorized real AO contractions.

Pair coordinates are unscaled lower triangular (p,q), p>=q.
No dense pair metric or four-index array is needed by the direct path.
Atomic units. Residual diagonal is a PSD-metric diagnostic, not a force bound.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ERIFactors:
    n: int
    packed: torch.Tensor  # (n*(n+1)//2, rank)
    residual: float = 0.
    converged: bool = True

    def __post_init__(self):
        if self.n<1 or self.packed.ndim!=2 or len(self.packed)!=self.n*(self.n+1)//2:
            raise ValueError("invalid pair factors")
        if self.packed.is_complex() or not torch.isfinite(self.packed).all():
            raise ValueError("finite real factors required")

    @property
    def shape(self): return (self.n,)*4

    @property
    def rank(self): return self.packed.shape[1]

    def is_complex(self): return self.packed.is_complex()

    def matrices(self,start=0,stop=None):
        i,j=torch.tril_indices(self.n,self.n,device=self.packed.device)
        values=self.packed[:,start:stop].T
        out=values.new_zeros((len(values),self.n,self.n))
        out[:,i,j]=values;out[:,j,i]=values
        return out

    def jk(self,p,*,batch=32):
        if p.shape!=(self.n,self.n) or batch<1: raise ValueError("invalid density or batch")
        j=torch.zeros_like(p);k=torch.zeros_like(p)
        for a in range(0,self.rank,batch):
            l=self.matrices(a,a+batch)
            j+=torch.einsum("xpq,x->pq",l,torch.einsum("xrs,rs->x",l,p))
            k+=torch.einsum("xpr,rs,xqs->pq",l,p,l)
        return j,k

    def coulomb(self,p,*,batch=32):
        j=torch.zeros_like(p)
        for a in range(0,self.rank,batch):
            l=self.matrices(a,a+batch)
            j+=torch.einsum("xpq,x->pq",l,torch.einsum("xrs,rs->x",l,p))
        return j

    def transform(self,c,*,batch=32):
        if c.ndim!=2 or c.shape[0]!=self.n or c.is_complex():
            raise ValueError("real AO-to-MO coefficients required")
        n=c.shape[1];i,j=torch.tril_indices(n,n,device=c.device);parts=[]
        for a in range(0,self.rank,batch):
            f=torch.einsum("pi,xpq,qj->xij",c,self.matrices(a,a+batch),c)
            parts.append(f[:,i,j].T)
        packed=torch.cat(parts,1) if parts else c.new_zeros((len(i),0))
        # AO residual is not invariant under a nonorthogonal basis transform.
        return ERIFactors(n,packed,float("nan"),False)

    def dense(self,*,max_ao=24):
        if self.n>max_ao: raise ValueError("dense ERI reconstruction cap exceeded")
        l=self.matrices()
        return torch.einsum("xpq,xrs->pqrs",l,l)


def pivoted_cholesky(n,element=None,*,tolerance=1e-8,max_rank=None,require_converged=True,
                     diagonal=None,column=None):
    """element(i,j) evaluates a Coulomb metric entry in packed pair coordinates.

    Evaluates the diagonal and selected columns only. O(pair_count*rank)
    storage. If max_rank prevents convergence, raise by default.
    """
    if n<1 or tolerance<=0: raise ValueError("invalid Cholesky controls")
    m=n*(n+1)//2;limit=m if max_rank is None else min(m,max_rank)
    if limit<1: raise ValueError("rank cap must be positive")
    if element is None and (diagonal is None or column is None):
        raise ValueError("provide scalar callback or both batched callbacks")
    diag=torch.as_tensor(diagonal() if diagonal is not None else [element(i,i) for i in range(m)],dtype=torch.float64).clone()
    if diag.shape!=(m,): raise ValueError("invalid metric diagonal shape")
    if not torch.isfinite(diag).all() or diag.min() < -tolerance:
        raise ValueError("invalid Coulomb metric diagonal")
    residual=diag.clamp_min(0)
    # Grow contiguous storage geometrically, avoiding an O(m*r) stack on each pivot.
    capacity=min(8,limit);storage=diag.new_empty((capacity,m));rank=0
    for _ in range(limit):
        pivot=int(residual.argmax());value=float(residual[pivot])
        if value<=tolerance: break
        col=torch.as_tensor(column(pivot) if column is not None else [element(i,pivot) for i in range(m)],dtype=diag.dtype).clone()
        if col.shape!=(m,): raise ValueError("invalid metric column shape")
        if rank:
            l=storage[:rank];col=col-l.T@l[:,pivot]
        if not torch.isfinite(col).all(): raise ValueError("invalid metric column")
        col=col/(value**.5)
        next_residual=residual-col.square()
        if next_residual.min() < -max(tolerance,1e-10*float(diag.abs().max())):
            raise ValueError("metric not PSD or inconsistent integral callback")
        if rank==capacity:
            capacity=min(limit,capacity*2)
            new=diag.new_empty((capacity,m));new[:rank]=storage[:rank];storage=new
        storage[rank]=col;rank+=1
        residual=next_residual.clamp_min(0)
    error=float(residual.max())
    if require_converged and error>tolerance:
        raise RuntimeError("Cholesky rank cap reached before residual tolerance")
    return ERIFactors(n,storage[:rank].T.contiguous(),
                      error,error<=tolerance)


def coulomb_exchange(eri,p):
    if hasattr(eri,"jk"): return eri.jk(p)
    return torch.einsum("pqrs,rs->pq",eri,p),torch.einsum("prqs,rs->pq",eri,p)


def coulomb(eri,p):
    return eri.coulomb(p) if hasattr(eri,"coulomb") else torch.einsum("pqrs,rs->pq",eri,p)
