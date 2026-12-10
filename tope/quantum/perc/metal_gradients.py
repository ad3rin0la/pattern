"""AO Lagrangian contractions and analytic native UHF gradients (atomic units)."""
import itertools
import numpy as np
import torch
from .integrals import molecular_integrals,_pair,_kinetic,_attraction,_overlap,_repulsion
from .gradients import _primitive,_derivative,_attraction_center
from .open_shell import uhf

def lagrangian_forces(ints,atomic_numbers,positions,density,eri_weight,overlap_weight,*,mm_positions=None,mm_charges=None):
    """Contract a stationary AO Lagrangian.

    density = coefficient of dh; eri_weight = coefficient of d(ij|kl),
    including all factors; overlap_weight = negative coefficient of dS.
    Correlated callers MUST supply relaxed response/Z-vector coefficients
    for their method and orbital constraints. Bare correlated RDMs alone
    are not sufficient for nonvariational or nonstationary orbitals.
    Returns QM and MM forces. Real dense reference contraction only.
    """
    R=np.asarray(torch.as_tensor(positions,dtype=torch.float64).detach().cpu())
    M=np.empty((0,3)) if mm_positions is None else np.asarray(torch.as_tensor(mm_positions,dtype=torch.float64).detach().cpu())
    q=np.empty(0) if mm_charges is None else np.asarray(torch.as_tensor(mm_charges,dtype=torch.float64).detach().cpu())
    if M.shape!=(len(q),3) or R.shape!=(len(atomic_numbers),3):
        raise ValueError("invalid QM or MM geometry")
    centers=np.concatenate((R,M));z=np.asarray(tuple(atomic_numbers)+tuple(q),dtype=float)
    grad=np.zeros_like(centers)
    def array(x):
        t=torch.as_tensor(x)
        if t.is_complex():raise ValueError("real Lagrangian coefficients required")
        a=t.detach().cpu().numpy()
        if not np.isfinite(a).all():raise ValueError("nonfinite Lagrangian coefficient")
        return a
    P,G,W=map(array,(density,eri_weight,overlap_weight))
    n=len(ints.aos)
    if P.shape!=(n,n) or W.shape!=(n,n) or G.shape!=(n,n,n,n):
        raise ValueError("invalid Lagrangian coefficient shapes")
    aos=ints.aos;n=len(aos)
    primitives=[_primitive(a,R) for a in aos]
    # Nuclear-nuclear and QM-nuclear/MM interactions; no MM-MM.
    for i in range(len(R)):
        for j in range(i+1,len(centers)):
            d=centers[i]-centers[j];g=-z[i]*z[j]*d/np.linalg.norm(d)**3
            grad[i]+=g;grad[j]-=g
    for i,j in itertools.product(range(n),repeat=2):
        for a,b in itertools.product(primitives[i],primitives[j]):
            w=a[3]*b[3];args=(a[:3],b[:3])
            if w==0: continue
            def core(A,B):
                pair=_pair(*A,*B)
                return _kinetic(*A,*B)-sum(Z*_attraction(pair,X) for Z,X in zip(z,centers))
            def overlap(A,B): return _overlap(*A,*B)
            for slot,index in enumerate((i,j)):
                for k in range(3):
                    grad[aos[index].atom,k]+=w*(P[i,j]*_derivative(args,slot,k,core)-W[i,j]*_derivative(args,slot,k,overlap))
            pair=_pair(*args[0],*args[1])
            for m,(Z,X) in enumerate(zip(z,centers)):
                for k in range(3):
                    grad[m,k]-=w*P[i,j]*Z*_attraction_center(pair,X,k)
    for i,j,k,l in itertools.product(range(n),repeat=4):
        # Coefficient for derivative of (ij|kl) in chemists' notation.
        weight=G[i,j,k,l]
        if abs(weight)<1e-16: continue
        def rep(A,B,C,D): return _repulsion(_pair(*A,*B),_pair(*C,*D))
        for a,b,c,d in itertools.product(*(primitives[x] for x in (i,j,k,l))):
            w=weight*a[3]*b[3]*c[3]*d[3]
            if w==0: continue
            args=(a[:3],b[:3],c[:3],d[:3])
            for slot,index in enumerate((i,j,k,l)):
                for axis in range(3):
                    grad[aos[index].atom,axis]+=w*_derivative(args,slot,axis,rep)
    return torch.from_numpy(-grad[:len(R)]),torch.from_numpy(-grad[len(R):])

def uhf_analytic_forces(atomic_numbers,positions,*,spin,scf_options=None,**options):
    """Stationary UHF analytic forces, including fixed-MM reaction forces.

    Dense, exact ERIs only. C++ may generate integrals but derivatives use
    the Python reference recurrence; no compressed or screened gradients.
    """
    if options.get("eri_format","dense")!="dense":
        raise ValueError("dense ERIs required for UHF analytic forces")
    ints=molecular_integrals(atomic_numbers,positions,**options)
    r=uhf(ints.core,ints.eri,ints.overlap,ints.electrons,spin=spin,
          constant=ints.constant,**(scf_options or {}))
    a,b=r.density;P=a+b
    G=.5*torch.einsum("ij,kl->ijkl",P,P)
    for p in (a,b): G-=.5*torch.einsum("ik,jl->ijkl",p,p)
    W=torch.zeros_like(P)
    for i,k in enumerate(r.occupations):
        c=r.orbitals[i,:,:k]
        W+=(c*r.orbital_energies[i,:k])@c.T
    f,m=lagrangian_forces(ints,atomic_numbers,positions,P,G,W,
                          mm_positions=options.get("mm_positions"),mm_charges=options.get("mm_charges"))
    return r,f,m
