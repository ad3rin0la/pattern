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
    from .manybody_hf import ManyBodyInteraction
    if "interaction" in options or isinstance(options.get("eri_format"), ManyBodyInteraction):
        raise NotImplementedError("use finite_difference_forces with fixed many-body coefficients")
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


def device_rhf_forces(atomic_numbers, positions, execution, *, shells=None,
                      charge=0, max_ao=10, scf_options=None):
    """Stationary closed-shell forces in Ha/bohr, including Pulay and nuclei.

    Only isolated molecules with a converged real RHF solution are supported.
    Differentiate integral contractions, not the SCF iteration or eigensolver.
    """
    from .device_gaussian import device_integrals
    from .compression.cholesky import coulomb_exchange

    opts = dict(scf_options or {})
    if opts.get("core_correction") is not None:
        raise ValueError("core correction derivatives not supplied")
    opts.setdefault("tolerance", 1e-5 if execution.dtype == torch.float32 else 1e-10)
    xyz = positions if isinstance(positions, torch.Tensor) else torch.as_tensor(positions, dtype=torch.double)
    r = execution.tensor(xyz).detach().requires_grad_()
    mol = device_integrals(atomic_numbers, r, shells=shells, charge=charge, max_ao=max_ao)
    with torch.no_grad():
        result = rhf(mol.core, mol.eri, mol.overlap, mol.electrons,
                     constant=mol.constant, execution=execution, **opts)
        occ = result.orbitals[:, :mol.electrons//2]
        w = 2*(occ*result.orbital_energies[:mol.electrons//2]) @ occ.T
    p = result.density
    j, k = coulomb_exchange(mol.eri, p)
    lagrangian = mol.constant + (p*(mol.core + .5*j - .25*k) - w*mol.overlap).sum()
    return result, -torch.autograd.grad(lagrangian, r)[0]


def _lowdin_first_order(overlap, execution):
    """Symmetric inverse square root and its first derivative, including degeneracies."""
    with torch.no_grad():
        s, u = execution.eigh(overlap)
        if s.min() <= 1e-6:
            raise ValueError("ill-conditioned overlap in tree force calculation")
        d = s.sqrt()
        x = (u / d) @ u.T
        # Divided difference of s**(-1/2), continuous for repeated eigenvalues.
        kernel = -1 / (d[:, None]*d[None, :]*(d[:, None]+d[None, :]))
    ds = overlap - overlap.detach()
    return x + u @ (kernel * (u.T @ ds @ u)) @ u.T


def device_tree_forces(atomic_numbers, positions, execution, *, shells=None,
                       charge=0, two_spin=0, cap=4, sweeps=8):
    """Energy and first nuclear forces for a stationary real SU(2) tree.

    Small isolated molecules only (2-4 spatial orbitals). Fixed balanced
    topology and rank. Uses the variational envelope derivative at the
    converged state, including the geometry-dependent Löwdin transformation.
    """
    from .device_gaussian import device_integrals
    from .mps_solver import fermion_string
    from .compression.spin_tree import orbital_site, balanced
    from .compression.su2_dmrg import SU2TreeDMRG, ProductTerm, group_spinorbital_terms
    from .compression.tree_execution import _Messages

    xyz = positions if isinstance(positions, torch.Tensor) else torch.as_tensor(positions, dtype=torch.double)
    r = execution.tensor(xyz).detach().requires_grad_()
    mol = device_integrals(atomic_numbers, r, shells=shells, charge=charge, max_ao=4)
    n = len(mol.aos)
    if n < 2:
        raise ValueError("tree requires at least two spatial orbitals")
    x = _lowdin_first_order(mol.overlap, execution)
    h = x.T @ mol.core @ x
    g = torch.einsum("abcd,ap,bq,cr,ds->pqrs", mol.eri, x, x, x, x)
    operators, weights = [], []

    def add(weight, *string):
        operators.append(fermion_string(2*n, string))
        weights.append(weight)

    add(mol.constant)
    for i, j in itertools.product(range(2*n), repeat=2):
        if i % 2 == j % 2:
            add(h[i//2, j//2], (i, True), (j, False))
    for i, j, k, l in itertools.product(range(n), repeat=4):
        for a, b in itertools.product(range(2), repeat=2):
            add(.5*g[i, j, k, l], (2*i+a, True), (2*k+b, True),
                (2*l+b, False), (2*j+a, False))
    coeff = torch.stack(weights)
    terms = group_spinorbital_terms(ProductTerm(c, o) for c, o in
                                    zip(coeff.detach().cpu().tolist(), operators))
    tree = SU2TreeDMRG([orbital_site()]*n, balanced(range(n)),
                       (mol.electrons, two_spin, two_spin), cap=cap)
    tol = 5e-6 if execution.dtype == torch.float32 else 1e-11
    tree.canonicalize()
    energy = tree.sweep(terms, sweeps, tolerance=tol, execution=execution)
    if not tree.converged:
        raise RuntimeError("tree energy did not converge")
    # Keep even zero-weight strings here: their derivatives may be nonzero.
    cores = {id(node): execution.tensor(tree._core(node)) for node in tree.nodes}
    values = []
    for start in range(0, len(terms), tree.batch):
        ops = [execution.tensor(torch.stack(site)) for site in
               zip(*(t.operators for t in terms[start:start+tree.batch]))]
        messages = _Messages(tree.root, cores, ops, False)
        values.append(messages.inside(tree.root).flatten())
    means = torch.cat(values)
    stationary = coeff @ (means / means[0])
    if abs(float(stationary.detach())-energy) > 10*tol:
        raise RuntimeError("tree energy inconsistent with derivative state")
    return stationary.detach(), -torch.autograd.grad(stationary, r)[0]
