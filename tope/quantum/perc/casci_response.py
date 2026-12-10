"""Native RHF-based CASCI orbital Z-vector and analytic AO force contraction.

Small dense real reference. The active wavefunction must be stationary for
the active Hamiltonian; RDMs are unrelaxed, spin-summed and in the specified
ordered active MOs. This is CASCI orbital response, not post-NEVPT2 or
state-averaged/truncated-DMRG orbital response.
"""
import torch
from .orbital_response import rotation
from .spin_dmrg_scf import active_integrals
from .correlated import ao_to_mo
from .metal_gradients import lagrangian_forces

def casci_zvector(ints,C,ncore,nactive,nocc,d,G,*,tol=1e-7,max_rotations=256):
    """Return relaxed coefficients dh, dERI, -dS and orbital adjoint.

    Reference is stationary RHF with nocc occupied spatial orbitals.
    The active window must contain all occupied orbitals not frozen.
    """
    h,g,S=ints.core,ints.eri,ints.overlap
    n=len(h)
    if not isinstance(g,torch.Tensor) or C.shape!=(n,n) or not 0<=ncore<=nocc<=ncore+nactive<=n or d.shape!=(nactive,nactive) or G.shape!=(nactive,)*4:
        raise ValueError("invalid dense CASCI orbital response data")
    if not torch.allclose(C.T@S@C,torch.eye(n,dtype=h.dtype),atol=tol):
        raise ValueError("orthonormal MO basis required")
    def block(i):return 0 if i<ncore else (1 if i<ncore+nactive else 2)
    pairs=[(i,j) for i in range(n) for j in range(i+1,n)
           if (i<nocc)!=(j<nocc) or block(i)!=block(j)]
    if len(pairs)>max_rotations:raise ValueError("orbital response cap exceeded")
    # Fix AO metric gauge via differentiable Cholesky in the reference MO frame.
    C=C.detach();d=d.detach();G=G.detach()
    h=h.detach().requires_grad_(True);g=g.detach().requires_grad_(True);S=S.detach().requires_grad_(True)
    x=h.new_zeros(len(pairs),requires_grad=True)
    def integrals(x):
        L=torch.linalg.cholesky(C.T@S@C)
        Q=C@torch.linalg.solve_triangular(L.T,torch.eye(n,dtype=h.dtype),upper=True)
        return ao_to_mo(h,g,Q@rotation(n,pairs,x))
    def hf_residual(x):
        a,b=integrals(x);F=a.clone()
        for k in range(nocc):F=F+2*b[:,:,k,k]-b[:,k,k,:]
        return torch.stack([F[i,j] for i,j in pairs])
    def ci_energy(x):
        a,b=integrals(x);aa,bb,ec=active_integrals(a,b,ncore,nactive)
        return ec+(d*aa).sum()+(G*bb).sum()
    E=ci_energy(x)
    if len(pairs):
        r=hf_residual(x)
        if r.norm()>tol:raise ValueError("RHF canonical orbital residual is not stationary")
        A=torch.stack([torch.autograd.grad(v,x,retain_graph=True)[0] for v in r])
        b=torch.autograd.grad(E,x,retain_graph=True)[0]
        if torch.linalg.svdvals(A).min()<1e-9:raise ValueError("singular RHF response")
        z=torch.linalg.solve(A.T,b).detach()
        L=E-(z*r).sum()
    else:z=x.detach();L=E
    P,W2,ds=torch.autograd.grad(L,(h,g,S))
    return dict(density=P.detach(),eri_weight=W2.detach(),overlap_weight=-ds.detach(),
                zvector=z,energy=E.detach()+ints.constant)

def casci_analytic_forces(ints,z,R,C,ncore,nactive,nocc,d,G,*,mm_positions=None,mm_charges=None,**options):
    a=casci_zvector(ints,C,ncore,nactive,nocc,d,G,**options)
    f,m=lagrangian_forces(ints,z,R,a["density"],a["eri_weight"],a["overlap_weight"],
                          mm_positions=mm_positions,mm_charges=mm_charges)
    return a,f,m
