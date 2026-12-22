"""Self-consistent variational induced point-dipole embedding for native RHF.

Atomic units. Fixed MM charges optional, MM-MM electrostatic energy excluded.
Undamped point dipoles: reject non-positive-definite polarization Hessians.
No analytic polarizable embedding forces or periodic boundary conditions.
"""
import numpy as np
import torch
from .integrals import molecular_integrals,_pair
from .gradients import _attraction_center
from .electronic import rhf


def field_integrals(aos,positions,sites):
    R=np.asarray(torch.as_tensor(positions,dtype=torch.float64).detach().cpu())
    M=np.asarray(torch.as_tensor(sites,dtype=torch.float64).detach().cpu())
    n=len(aos);out=np.zeros((len(M),3,n,n))
    for i,A in enumerate(aos):
        for j,B in enumerate(aos[:i+1]):
            for a,u in zip(A.exponents,A.weights):
                for b,v in zip(B.exponents,B.weights):
                    pair=_pair(a,A.angular,tuple(R[A.atom]),b,B.angular,tuple(R[B.atom]))
                    for k,C in enumerate(M):
                        for axis in range(3):
                            out[k,axis,i,j]+=u*v*_attraction_center(pair,C,axis)
            out[:,:,j,i]=out[:,:,i,j]
    return torch.from_numpy(out)


def polarizable_rhf(atomic_numbers,positions,sites,alpha,*,fixed_charges=None,
                     damping=.5,tolerance=1e-8,max_iter=100,scf_options=None,**options):
    """Return total variational energy, SCF result, dipoles and residual."""
    R=torch.as_tensor(positions,dtype=torch.float64);M=torch.as_tensor(sites,dtype=torch.float64)
    a=torch.as_tensor(alpha,dtype=torch.float64)
    if M.ndim!=2 or M.shape[-1]!=3 or a.shape!=(len(M),) or not len(M) or torch.any(a<=0):
        raise ValueError("positive isotropic polarizabilities required")
    if not 0<=damping<1 or max_iter<1 or tolerance<=0: raise ValueError("invalid iteration controls")
    q=torch.zeros(len(M),dtype=torch.float64) if fixed_charges is None else torch.as_tensor(fixed_charges,dtype=torch.float64)
    from .manybody_hf import molecular_interaction
    molecular_interaction(options)
    ints=molecular_integrals(atomic_numbers,R,mm_positions=M,mm_charges=q,**options)
    field=field_integrals(ints.aos,R,M)
    d=M[:,None,:]-R[None,:,:]
    en=(d/d.norm(dim=-1)[...,None]**3*R.new_tensor(atomic_numbers)[None,:,None]).sum(1)
    H=torch.diag(a.repeat_interleave(3).reciprocal())
    eye=torch.eye(3,dtype=R.dtype)
    for i in range(len(M)):
        for j in range(i):
            d=M[i]-M[j];r=d.norm()
            if r==0: raise ValueError("coincident polarizable sites")
            T=3*torch.outer(d,d)/r**5-eye/r**3
            H[3*i:3*i+3,3*j:3*j+3]=-T
            H[3*j:3*j+3,3*i:3*i+3]=-T
            en[i]+=q[j]*d/r**3;en[j]-=q[i]*d/r**3
    if torch.linalg.eigvalsh(H).min()<=1e-10: raise ValueError("polarization catastrophe: unstable dipole Hessian")
    mu=torch.linalg.solve(H,en.flatten()).reshape_as(M)
    if scf_options and "core_correction" in scf_options: raise ValueError("external core correction not supported")
    for _ in range(max_iter):
        correction=-torch.einsum("ka,kapq->pq",mu,field)
        res=rhf(ints.core,ints.eri,ints.overlap,ints.electrons,constant=ints.constant,core_correction=correction,**(scf_options or {}))
        ef=en+torch.einsum("pq,kapq->ka",res.density,field)
        residual=torch.linalg.norm(H@mu.flatten()-ef.flatten())
        if residual<tolerance:
            # Electronic coupling already in SCF energy, add only dipole cost and permanent field coupling.
            total=res.energy+.5*mu.flatten()@(H@mu.flatten())-(mu*en).sum()
            return total,res,mu,residual
        new=torch.linalg.solve(H,ef.flatten()).reshape_as(mu)
        mu=damping*mu+(1-damping)*new
    raise RuntimeError("self-consistent polarization failed to converge")
