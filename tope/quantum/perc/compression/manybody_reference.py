"""Frozen-geometry fragment many-body expansion with force labels.

An order is the number of complete fragments, not the number of electrons
or atoms. Subset calculations must share method, basis convention,
boundary conditions and chemically consistent fragment charge/spin.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ManyBodyReference:
    coefficients: dict
    force_coefficients: dict
    energies: torch.Tensor
    forces: torch.Tensor


def fragment_expansion(z,r,fragments,solver,*,max_fragments=6,fragment_charges=None):
    """Enumerate complete subsets, then Möbius transform E and padded F.

    solver(z_subset,R_subset) -> (scalar E, atomic F). Returns cumulative
    orders 1..N. Full subset is the reference; no relaxation or ghost basis
    is added implicitly. Counterpoise correction is caller responsibility.
    """
    fragments=tuple(tuple(f) for f in fragments)
    n=len(fragments)
    if not 1<=n<=max_fragments or sorted(i for f in fragments for i in f)!=list(range(len(z))) or any(not f for f in fragments):
        raise ValueError("nonempty fragments must partition atoms")
    if r.shape!=(len(z),3):raise ValueError("invalid geometry")
    if fragment_charges is not None and (len(fragment_charges)!=n or any(int(q)!=q for q in fragment_charges)):
        raise ValueError("one integer charge per fragment required")
    e={0:r.new_zeros(())};f={0:torch.zeros_like(r)}
    for mask in range(1,1<<n):
        ids=sorted(i for k,frag in enumerate(fragments) if mask&(1<<k) for i in frag)
        args=([int(z[i]) for i in ids],r[ids])
        if fragment_charges is None:v,g=solver(*args)
        else:v,g=solver(*args,charge=sum(q for k,q in enumerate(fragment_charges) if mask&(1<<k)))
        v=torch.as_tensor(v,dtype=r.dtype,device=r.device).detach()
        g=torch.as_tensor(g,dtype=r.dtype,device=r.device).detach()
        if v.ndim or g.shape!=(len(ids),3) or not torch.isfinite(v) or not torch.isfinite(g).all():
            raise ValueError("invalid subset energy/force")
        e[mask]=v;f[mask]=torch.zeros_like(r);f[mask][ids]=g
    full_e=e[(1<<n)-1].clone();full_f=f[(1<<n)-1].clone()
    for k in range(n):
        bit=1<<k
        for mask in range(1<<n):
            if mask&bit:
                e[mask]=e[mask]-e[mask^bit]
                f[mask]=f[mask]-f[mask^bit]
    def key(mask):return tuple(k for k in range(n) if mask&(1<<k))
    energies=torch.stack([sum((v for m,v in e.items() if m.bit_count()<=k),r.new_zeros(())) for k in range(1,n+1)])
    forces=torch.stack([sum((v for m,v in f.items() if m.bit_count()<=k),torch.zeros_like(r)) for k in range(1,n+1)])
    torch.testing.assert_close(energies[-1],full_e,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(forces[-1],full_f,atol=1e-9,rtol=1e-9)
    return ManyBodyReference({key(m):v for m,v in e.items()},{key(m):v for m,v in f.items()},energies,forces)


def native_rhf_subset(**options):
    """Neutral closed-shell RHF in atomic units; native fixed-geometry forces."""
    from ..gradients import rhf_analytic_forces
    def solve(z,r,**subset_options):
        result,f,_=rhf_analytic_forces(z,r,**{**options,**subset_options})
        return result.energy,f
    return solve
