"""Translation-invariant reciprocal-space higher-order finite-cell residual.

A term is a symmetrized product of k Fourier density channels, with
integer reciprocal wavevectors summing to zero. Distinct base sites
are enforced by subset dynamic programming. This is a compressed
periodic Fourier ansatz, not an Ewald identity for arbitrary image kernels.
"""
from math import factorial,pi
import torch
from torch import nn

def distinct_mode_product(v):
    """v[n,k] complex factors; sum distinct assignments divided by k!."""
    n,k=v.shape
    if not 2<=k<=8:raise ValueError("mode order cap is eight")
    states=[v.new_ones(())]+[v.new_zeros(()) for _ in range((1<<k)-1)]
    for i in range(n):
        prev=states
        states=[prev[0]]
        for mask in range(1,1<<k):
            states.append(prev[mask]+sum(v[i,j]*prev[mask^(1<<j)] for j in range(k) if mask&(1<<j)))
    return states[-1]/factorial(k)

class ReciprocalManyBody(nn.Module):
    """Fixed set of wavevector tuples, trainable real coefficients.

    R and cell in angstrom, output coefficient convention eV.
    Cell row lattice vectors, including triclinic cells. Weights are
    scalar atom/modal factors; if geometry-dependent retain their graph.
    """
    def __init__(self,modes,coefficients=None):
        super().__init__()
        raw=torch.as_tensor(modes)
        if raw.ndim!=3 or raw.shape[-1]!=3 or not 2<=raw.shape[1]<=8 or not len(raw) or not torch.equal(raw,raw.round()) or (raw.sum(1)!=0).any():
            raise ValueError("integer momentum-conserving modes required")
        self.register_buffer("modes",raw.long())
        c=torch.zeros(len(raw)) if coefficients is None else torch.as_tensor(coefficients)
        if c.shape!=(len(raw),) or not c.is_floating_point():raise ValueError("invalid coefficients")
        self.coefficients=nn.Parameter(c.clone())
    def forward(self,R,cell,weights=None):
        A=torch.as_tensor(cell,dtype=R.dtype,device=R.device)
        if A.shape==(3,):A=torch.diag(A)
        if A.shape!=(3,3) or torch.linalg.det(A).abs()<1e-12:raise ValueError("invalid lattice")
        frac=R@torch.linalg.inv(A);k=self.modes.shape[1]
        if weights is None:weights=R.new_ones((len(R),k))
        if weights.shape!=(len(R),k):raise ValueError("invalid channel weights")
        e=R.sum()*0
        for modes,c in zip(self.modes,self.coefficients):
            phase=2*pi*frac@modes.to(R).T
            v=weights*torch.complex(phase.cos(),phase.sin())
            e=e+c*distinct_mode_product(v).real
        return e

def periodic_rank_features(R,cell,modes,weights=None):
    """Feature vector for offline least-squares fit / rank selection."""
    A=torch.as_tensor(cell,dtype=R.dtype,device=R.device)
    if A.shape==(3,):A=torch.diag(A)
    frac=R@torch.linalg.inv(A);out=[]
    for m in modes:
        m=torch.as_tensor(m,device=R.device)
        if m.ndim!=2 or m.shape[1]!=3 or (m.sum(0)!=0).any() or not torch.equal(m,m.round()):raise ValueError("invalid modes")
        p=2*pi*frac@m.to(R).T
        w=1 if weights is None else weights
        out.append(distinct_mode_product(w*torch.complex(p.cos(),p.sin())).real)
    return torch.stack(out)
