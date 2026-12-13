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
    pivots: tuple = ()
    screening_bound: float = 0.

    @property
    def total_entry_bound(self):
        return self.residual+self.screening_bound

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
                     diagonal=None,column=None,fixed_pivots=None,update_block=8192,screening_threshold=0., execution=None):
    """element(i,j) evaluates a Coulomb metric entry in packed pair coordinates.

    Evaluates the diagonal and selected columns only. O(pair_count*rank)
    storage. If max_rank prevents convergence, raise by default.
    """
    if n<1 or tolerance<=0 or update_block<1 or not 0<=screening_threshold< float("inf"):
        raise ValueError("invalid Cholesky controls")
    if fixed_pivots is not None and screening_threshold:
        raise ValueError("fixed-pivot derivative path requires unscreened metric")
    m=n*(n+1)//2;limit=m if max_rank is None else min(m,max_rank)
    if limit<1: raise ValueError("rank cap must be positive")
    if element is None and (diagonal is None or column is None):
        raise ValueError("provide scalar callback or both batched callbacks")
    def metric_tensor(values):
        if execution is None:
            return torch.as_tensor(values, dtype=torch.float64).clone()
        if isinstance(values, torch.Tensor):
            return execution.tensor(values).clone()
        return torch.as_tensor(values, dtype=execution.dtype, device=execution.device)

    diag=metric_tensor(diagonal() if diagonal is not None else [element(i,i) for i in range(m)])
    if diag.dtype == torch.float32 and tolerance < torch.finfo(diag.dtype).eps * float(diag.abs().max()):
        raise ValueError("requested tolerance below FP32 metric resolution")
    if diag.shape!=(m,): raise ValueError("invalid metric diagonal shape")
    if not torch.isfinite(diag).all() or diag.min() < -tolerance:
        raise ValueError("invalid Coulomb metric diagonal")
    # Project out whole AO-pair rows/columns, not individual entries.
    # D G D remains PSD. Schwarz bounds every discarded entry.
    bound=0.
    active=torch.ones_like(diag,dtype=torch.bool)
    if screening_threshold:
        root=diag.clamp_min(0).sqrt()
        active=root*root.max()>screening_threshold
        if (~active).any():bound=float(root[~active].max()*root.max())
    residual=diag.clamp_min(0)*active
    if fixed_pivots is not None:
        fixed_pivots=tuple(int(p) for p in fixed_pivots)
        if len(fixed_pivots)>limit or len(set(fixed_pivots))!=len(fixed_pivots) or any(not 0<=p<m for p in fixed_pivots):
            raise ValueError("invalid fixed pivot sequence")
        limit=len(fixed_pivots)
    pivots=[]
    # Grow contiguous storage geometrically, avoiding an O(m*r) stack on each pivot.
    capacity=min(8,limit);storage=diag.new_empty((capacity,m));rank=0
    for step in range(limit):
        pivot=int(residual.argmax()) if fixed_pivots is None else fixed_pivots[step]
        value=float(residual[pivot])
        if fixed_pivots is None and value<=tolerance: break
        if value<=1e-15*max(1.,float(diag.max())):
            raise RuntimeError("fixed pivot is numerically singular")
        col=metric_tensor(column(pivot) if column is not None else [element(i,pivot) for i in range(m)])
        if col.shape!=(m,): raise ValueError("invalid metric column shape")
        col=col*active
        if rank:
            l=storage[:rank];pivot_row=l[:,pivot].contiguous()
            # Disjoint packed-pair tiles; BLAS/Torch controls CPU threading.
            for start in range(0,m,update_block):
                stop=min(m,start+update_block)
                col[start:stop]-=l[:,start:stop].T@pivot_row
        if not torch.isfinite(col).all(): raise ValueError("invalid metric column")
        if execution is not None and abs(float(col[pivot])-value) > max(tolerance, 1e-10*value):
            raise ValueError("inconsistent metric diagonal and pivot column")
        col=col/(value**.5)
        next_residual=residual-col.square()
        if next_residual.min() < -max(tolerance,1e-10*float(diag.abs().max())):
            raise ValueError("metric not PSD or inconsistent integral callback")
        if rank==capacity:
            capacity=min(limit,capacity*2)
            new=diag.new_empty((capacity,m));new[:rank]=storage[:rank];storage=new
        storage[rank]=col;rank+=1;pivots.append(pivot)
        residual=next_residual.clamp_min(0)
        if execution is not None:
            residual[pivot]=0
    error=float(residual.max())
    if require_converged and error>tolerance:
        raise RuntimeError("Cholesky rank cap reached before residual tolerance")
    return ERIFactors(n,storage[:rank].T.contiguous(),
                      error,error<=tolerance,tuple(pivots),bound)


def coulomb_exchange(eri,p):
    if hasattr(eri,"jk"): return eri.jk(p)
    return torch.einsum("pqrs,rs->pq",eri,p),torch.einsum("prqs,rs->pq",eri,p)


def coulomb(eri,p):
    return eri.coulomb(p) if hasattr(eri,"coulomb") else torch.einsum("pqrs,rs->pq",eri,p)


def differentiate_cholesky(factors,column_derivative):
    """Directional derivative for an unscreened, fixed pivot sequence.

    column_derivative(p) supplies dG[:,p]. Rank/pivot selection is
    deliberately not differentiated. No dense G or dG is allocated.
    """
    L=factors.packed
    if factors.screening_bound or len(factors.pivots)!=factors.rank:
        raise ValueError("unscreened factors with recorded pivots required")
    dL=torch.zeros_like(L)
    for k,p in enumerate(factors.pivots):
        dc=torch.as_tensor(column_derivative(p),dtype=L.dtype,device=L.device).clone()
        if dc.shape!=(len(L),) or not torch.isfinite(dc).all():
            raise ValueError("invalid derivative column")
        if k:
            dc-=dL[:,:k]@L[p,:k]+L[:,:k]@dL[p,:k]
        root=L[p,k]
        if root<=0:raise ValueError("nonpositive Cholesky pivot")
        dv=dc[p].clone()
        dL[:,k]=dc/root-L[:,k]*dv/(2*root.square())
    return dL


def rhf_factor_energy_derivative(factors,derivative,density,*,batch=32):
    """Stationary RHF two-electron energy derivative in packed factors."""
    d=ERIFactors(factors.n,derivative)
    out=density.new_zeros(())
    for k in range(0,factors.rank,batch):
        l=factors.matrices(k,k+batch);dl=d.matrices(k,k+batch)
        p=density
        out+=(torch.einsum("xpq,pq->x",l,p)*torch.einsum("xpq,pq->x",dl,p)).sum()
        out-=.5*torch.einsum("xpq,xqp->",p@l@p,dl)
    return out
