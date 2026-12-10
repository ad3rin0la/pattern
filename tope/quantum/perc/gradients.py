"""Analytic center derivatives and stationary RHF nuclear/MM forces.

Reference contraction, no finite-difference derivatives. All atomic units.
No learned core correction, DFT or polarizable-embedding gradients here.
"""
import itertools
import math
import numpy as np
import torch
from .integrals import (_overlap,_kinetic,_pair,_attraction,_repulsion,
                        _coulomb,molecular_integrals)
from .electronic import rhf


def _shift(l,k,d):
    v=list(l);v[k]+=d;return tuple(v)


def _variants(a,l,k):
    if l[k]: yield -l[k],_shift(l,k,-1)
    yield 2*a,_shift(l,k,1)


def _attraction_center(pair,C,k):
    p,P,terms=pair
    r=_coulomb(p,tuple(x-y for x,y in zip(P,C)))
    return -2*math.pi/p*sum(c*r(*_shift(ijk,k,1)) for ijk,c in terms)


def _primitive(ao,R):
    return tuple((a,ao.angular,tuple(R[ao.atom]),w) for a,w in zip(ao.exponents,ao.weights))


def _derivative(args,index,k,fn):
    a,l,A=args[index]
    total=0.
    for factor,new in _variants(a,l,k):
        changed=list(args);changed[index]=(a,new,A)
        total+=factor*fn(*changed)
    return total


def _two(fn,A,B): return fn(*A,*B)


def rhf_analytic_forces(atomic_numbers,positions,*,scf_options=None,**options):
    """Return (SCF result, QM forces, fixed-MM forces).

    Uses dE=P dh + 1/2 PP d(ERI-exchange/2) - W dS + dE_nuc.
    Evaluates full contractions directly; deliberately small-system only.
    """
    compressed=options.get("eri_format","dense")=="cholesky"
    if compressed and (options.get("backend","python")!="cpp" or options.get("fixed_pivots") is None or options.get("screening_threshold",0.)):
        raise ValueError("compressed analytic gradients require cpp, explicit fixed_pivots and no screening")
    if scf_options and scf_options.get("core_correction") is not None:
        raise ValueError("core correction derivatives not supplied")
    ints=molecular_integrals(atomic_numbers,positions,**options)
    res=rhf(ints.core,ints.eri,ints.overlap,ints.electrons,constant=ints.constant,**(scf_options or {}))
    R=np.asarray(torch.as_tensor(positions,dtype=torch.float64).detach().cpu())
    M=options.get("mm_positions");q=options.get("mm_charges")
    M=np.empty((0,3)) if M is None else np.asarray(torch.as_tensor(M,dtype=torch.float64).detach().cpu())
    q=np.empty(0) if q is None else np.asarray(torch.as_tensor(q,dtype=torch.float64).detach().cpu())
    centers=np.concatenate((R,M));z=np.asarray(tuple(atomic_numbers)+tuple(q),dtype=float)
    grad=np.zeros_like(centers)
    P=res.density.detach().numpy()
    C=res.orbitals[:,:ints.electrons//2]
    W=(2*(C*res.orbital_energies[:ints.electrons//2])@C.T).detach().numpy()
    if options.get("backend","python")=="cpp":
        from .native.gaussian import GaussianContext
        with GaussianContext(ints.aos,R,path=options.get("native_library")) as ctx:
            forces=ctx.gradient(centers,z,P,W,include_eri=not compressed)
            if compressed:
                from .compression.cholesky import differentiate_cholesky,rhf_factor_energy_derivative
                for atom in range(len(R)):
                    for axis in range(3):
                        dL=differentiate_cholesky(ints.eri,lambda p:ctx.column_derivative(p,atom,axis))
                        forces[atom,axis]-=float(rhf_factor_energy_derivative(ints.eri,dL,res.density))
        return res,torch.from_numpy(forces[:len(R)]),torch.from_numpy(forces[len(R):])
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
        weight=.5*P[i,j]*P[k,l]-.25*P[i,k]*P[j,l]
        if abs(weight)<1e-16: continue
        def rep(A,B,C,D): return _repulsion(_pair(*A,*B),_pair(*C,*D))
        for a,b,c,d in itertools.product(*(primitives[x] for x in (i,j,k,l))):
            w=weight*a[3]*b[3]*c[3]*d[3]
            if w==0: continue
            args=(a[:3],b[:3],c[:3],d[:3])
            for slot,index in enumerate((i,j,k,l)):
                for axis in range(3):
                    grad[aos[index].atom,axis]+=w*_derivative(args,slot,axis,rep)
    return res,torch.from_numpy(-grad[:len(R)]),torch.from_numpy(-grad[len(R):])
