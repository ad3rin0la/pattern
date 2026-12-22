"""Spin-resolved integral-driven UHF for native PERC (atomic units)."""
from dataclasses import dataclass
import torch
from .manybody_hf import ManyBodyInteraction, require_interaction, molecular_interaction

@dataclass(frozen=True)
class UHFResult:
    energy: torch.Tensor
    density: torch.Tensor
    orbitals: torch.Tensor
    orbital_energies: torch.Tensor
    residual: torch.Tensor
    iterations: int
    spin_squared: torch.Tensor
    occupations: tuple

def uhf(h, eri, overlap, electrons, *, spin, constant=0., initial_density=None,
        max_iter=200, tolerance=1e-9, damping=.3, diis_size=8, update="geometric"):
    """spin = Nalpha - Nbeta (2 Ms), not a guarantee of total spin S.

    Real spatial AO integrals, explicit ManyBodyInteraction. Returns both spin
    densities. Convergence does not establish orbital stability or the lowest
    solution; use multiple initial densities and compare spin diagnostics.
    """
    require_interaction(eri)
    n = h.shape[0]
    if (h.shape != (n,n) or overlap.shape != (n,n) or
            eri.n != n):
        raise ValueError("invalid integral shapes")
    if any(x.is_complex() or not torch.isfinite(x).all() for x in (h,overlap)):
        raise ValueError("finite real integrals required")
    if not torch.allclose(h,h.T) or not torch.allclose(overlap,overlap.T):
        raise ValueError("symmetric core and overlap required")
    if (int(electrons)!=electrons or int(spin)!=spin or
            (electrons+spin)%2 or electrons<1):
        raise ValueError("inconsistent electron count and spin")
    na,nb=int((electrons+spin)//2),int((electrons-spin)//2)
    if not (0<=na<=n and 0<=nb<=n):
        raise ValueError("invalid spin occupations")
    if not (0<=damping<1 and tolerance>0 and max_iter>=1 and diis_size>=0):
        raise ValueError("invalid SCF controls")
    s,u=torch.linalg.eigh(overlap)
    if (s<=1e-10).any():
        raise ValueError("singular AO overlap")
    x=(u*s.rsqrt())@u.T
    def diagonalize(f):
        eps,c=torch.linalg.eigh(x.T@f@x)
        c=x@c
        p=torch.stack([c[i,:,:k]@c[i,:,:k].T for i,k in enumerate((na,nb))])
        return eps,c,p
    root = overlap @ x
    def fock(p):
        return h + eri.field(p, root)
    def error(f,p):
        return x.T@(f@p@overlap-overlap@p@f)@x
    p=diagonalize(torch.stack((h,h)))[2] if initial_density is None else torch.as_tensor(initial_density,dtype=h.dtype,device=h.device).clone()
    if p.shape!=(2,n,n) or not torch.isfinite(p).all() or not torch.allclose(p,p.mT):
        raise ValueError("invalid initial spin densities")
    if update not in ("geometric", "density"):
        raise ValueError("invalid UHF update")
    if update == "geometric":
        from .electronic import _grassmann_step
        root = overlap @ x
        _, vectors = torch.linalg.eigh(root.T @ p @ root)
        frames = [x @ vectors[i,:,n-k:] for i,k in enumerate((na, nb))]
        p = torch.stack([q @ q.T for q in frames])
    history=[]
    for step in range(1,max_iter+1):
        f=fock(p)
        err=error(f,p)
        eps,c,new=diagonalize(f)
        res=torch.linalg.norm(err)
        if torch.linalg.norm(new-p)<=tolerance and res<=tolerance:
            fn=fock(new)
            residual=torch.linalg.norm(error(fn,new))
            if residual<=tolerance:
                e=torch.as_tensor(constant,dtype=h.dtype,device=h.device)+(new*h).sum() + eri.energy(new, root)
                ms=(na-nb)/2
                ss=ms*ms+(na+nb)/2-(c[0,:,:na].T@overlap@c[1,:,:nb]).square().sum()
                return UHFResult(e,new,c,eps,residual,step,ss,(na,nb))
        mixed=f
        if diis_size>=2:
            history.append((f,err.flatten()))
            history=history[-diis_size:]
            if len(history)>=2:
                es=torch.stack([v[1] for v in history])
                b=es@es.T
                m=len(history)
                scale=b.abs().max()
                if scale>0:
                    a=h.new_zeros((m+1,m+1))
                    a[:m,:m]=b/scale
                    a[:m,m]=a[m,:m]=-1
                    rhs=h.new_zeros(m+1);rhs[-1]=-1
                    try:
                        w=torch.linalg.solve(a,rhs)[:-1]
                        if torch.isfinite(w).all() and w.abs().max()<20:
                            mixed=sum(v[0]*wi for v,wi in zip(history,w))
                    except RuntimeError:
                        pass
        _, orbitals, trial = diagonalize(mixed)
        if update == "geometric":
            frames = [_grassmann_step(q, orbitals[i,:,:q.shape[1]], overlap, damping)
                      if q.shape[1] else q for i,q in enumerate(frames)]
            p = torch.stack([q @ q.T for q in frames])
        else:
            p=damping*p+(1-damping)*trial
    raise RuntimeError("native UHF failed to converge")

def molecular_uhf(atomic_numbers,positions,*,spin,scf_options=None,**integral_options):
    """Generate native Cartesian integrals (custom BSE shells for metals)."""
    from .integrals import molecular_integrals
    molecular_interaction(integral_options)
    ints=molecular_integrals(atomic_numbers,positions,**integral_options)
    return uhf(ints.core,ints.eri,ints.overlap,ints.electrons,spin=spin,
               constant=ints.constant,**(scf_options or {}))
