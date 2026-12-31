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


def fit_reciprocal_modes(modes,train,validation,*,rank_caps,energy_tol,force_tol,ridge=1e-10):
    """Offline sparse Fourier mode selection using train and validation jets.

    rows: R, cell, energy, forces; common matched residual baseline.
    Mode ordering must be fixed before seeing validation targets.
    Each candidate solves a joint linear E/F least squares problem.
    No geometry-dependent discrete rank changes during dynamics.
    """
    if min(energy_tol,force_tol)<=0 or ridge<0 or not train or not validation:raise ValueError("invalid fit controls")
    modes=torch.as_tensor(modes)
    def design(rows,rank):
        xx=[];yy=[]
        for row in rows:
            R=torch.as_tensor(row["R"],dtype=torch.float64).detach().requires_grad_(True)
            A=torch.as_tensor(row["cell"],dtype=R.dtype)
            f=periodic_rank_features(R,A,modes[:rank])
            g=torch.stack([-torch.autograd.grad(v,R,retain_graph=True)[0].flatten() for v in f],dim=-1)
            y=torch.as_tensor(row["forces"],dtype=R.dtype).flatten()
            if y.shape!=(R.numel(),):raise ValueError("invalid force label")
            xx.append(torch.cat((f[None]/energy_tol,g/force_tol),0).detach())
            yy.append(torch.cat((R.new_tensor([row["energy"]])/energy_tol,y/force_tol),0))
        return torch.cat(xx),torch.cat(yy)
    history=[];best=None
    for rank in sorted(set(rank_caps)):
        if not 1<=rank<=len(modes):raise ValueError("invalid mode cap")
        X,y=design(train,rank)
        reg=torch.eye(rank,dtype=X.dtype)*ridge**.5
        c=torch.linalg.lstsq(torch.cat((X,reg)),torch.cat((y,y.new_zeros(rank)))).solution
        model=ReciprocalManyBody(modes[:rank],c)
        de=[];df=[]
        for row in validation:
            R=torch.as_tensor(row["R"],dtype=torch.float64).detach().requires_grad_(True)
            e=model(R,row["cell"]);f=-torch.autograd.grad(e,R)[0]
            de.append(abs(float(e.detach())-row["energy"]))
            df.append(float((f-torch.as_tensor(row["forces"],dtype=f.dtype)).norm()))
        ok=max(de)<=energy_tol and max(df)<=force_tol
        report=dict(rank=rank,max_energy_error=max(de),max_force_l2=max(df),accepted=ok)
        history.append(report);best=model
        if ok:return model,history
    return best,history
