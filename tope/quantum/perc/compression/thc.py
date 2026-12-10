"""Projected tensor hypercontraction (THC) from integral-direct factors.

The caller supplies AO values X at interpolation points. Fit the central
metric by projection in packed pair coordinates, not by dense ERI formation.
Point selection and rank optimization remain explicit caller responsibilities.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class THCFactors:
    X: torch.Tensor
    Z: torch.Tensor
    factor_residual: float

    @property
    def shape(self): return (self.X.shape[0],)*4

    def is_complex(self): return self.X.is_complex()

    def coulomb(self,p):
        d=(self.X.T@p@self.X).diagonal()
        return (self.X*(self.Z@d))@self.X.T

    def jk(self,p):
        d=self.X.T@p@self.X
        return self.coulomb(p),self.X@(self.Z*d)@self.X.T

    def dense(self,*,max_ao=24):
        if len(self.X)>max_ao: raise ValueError("dense ERI cap exceeded")
        return torch.einsum("pa,qa,ab,rb,sb->pqrs",self.X,self.X,self.Z,self.X,self.X)


def fit_thc(factors,X,*,rcond=1e-10,tolerance=None,solver="pinv"):
    """Least squares on packed factors; reports relative factor residual.

    Does not fit the dense four-index metric. The result is PSD by construction.
    """
    if X.ndim!=2 or X.shape[0]!=factors.n or X.is_complex() or not X.shape[1]:
        raise ValueError("expected real AO interpolation matrix")
    i,j=torch.tril_indices(factors.n,factors.n,device=X.device)
    b=X[i]*X[j]
    # Weight off-diagonal pairs twice to match full matrix Frobenius metric.
    w=torch.where(i==j,1.,2.).to(X).sqrt()
    target=factors.packed*w[:,None]
    design=b*w[:,None]
    if solver=="lstsq":
        if design.device.type!="cpu": raise ValueError("rank-revealing gelsd requires CPU")
        y=torch.linalg.lstsq(design,target,rcond=rcond,driver="gelsd").solution
    elif solver=="pinv":
        y=torch.linalg.pinv(design,rtol=rcond)@target
    else: raise ValueError("unknown THC fit solver")
    residual=float(torch.linalg.norm((b@ y)*w[:,None]-target)/torch.linalg.norm(target).clamp_min(1e-30))
    if tolerance is not None and residual>tolerance:
        raise RuntimeError("THC projection did not meet factor tolerance")
    return THCFactors(X,y@y.T,residual)

def select_thc_points(ao_values,max_rank,*,max_elements=20000000):
    """Rank-revealing QR on weighted AO-product samples; bounded reference ISDF.

    ao_values is (grid,ao). Returns selected AO interpolation columns and
    point indices. Materializes the pair-by-grid design, not a four-index ERI;
    caller must cap grid size. QR is LAPACK-backed CPU.
    """
    import numpy as np
    from scipy.linalg import qr
    if ao_values.ndim!=2 or ao_values.is_complex() or max_rank<1 or not torch.isfinite(ao_values).all():
        raise ValueError("invalid grid values or rank")
    g,n=ao_values.shape;m=n*(n+1)//2
    if not g or not n or m*g>max_elements:
        raise ValueError("pair-by-grid selection cap exceeded")
    i,j=torch.tril_indices(n,n,device=ao_values.device)
    weight=torch.where(i==j,1.,2.).to(ao_values).sqrt()
    design=(ao_values[:,i]*ao_values[:,j]*weight).T.detach().cpu().numpy()
    _,_,piv=qr(np.asarray(design),mode="economic",pivoting=True,check_finite=False)
    ids=torch.as_tensor(piv[:min(max_rank,g,m)].copy(),device=ao_values.device,dtype=torch.long)
    return ao_values[ids].T,ids
