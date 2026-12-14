"""Native integral-driven closed-shell SCF, no external quantum solver.

All inputs in atomic units; ERIs in spatial chemists' notation (pq|rs).
Native molecular integral generation is available in .integrals. Analytic
nuclear derivatives, open-shell methods and periodic embedding are separate work. This is a molecular RHF reference path.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .compression.cholesky import coulomb_exchange


@dataclass(frozen=True)
class SCFResult:
    energy: Tensor
    density: Tensor
    orbitals: Tensor
    orbital_energies: Tensor
    residual: Tensor
    iterations: int


def rhf(h: Tensor, eri: Tensor, overlap: Tensor, electrons: int, *,
        constant=0., initial_density=None, max_iter=200, tolerance=1e-9,
        damping=0.5, core_correction=None, execution=None):
    """Solve RHF with symmetric orthogonalization and damped density iteration.

    core_correction is a real symmetric one-electron operator; it must not
    double count the baseline. No analytic nuclear forces are implied.
    """
    n = h.shape[0]
    if (h.shape != (n,n) or overlap.shape != (n,n) or
            eri.shape != (n,n,n,n) or not 0 < electrons <= 2*n or electrons % 2):
        raise ValueError("invalid integrals or closed-shell electron count")
    if not 0 <= damping < 1 or max_iter < 1 or tolerance <= 0:
        raise ValueError("invalid SCF controls")
    if any(x.is_complex() for x in (h, eri, overlap)):
        raise ValueError("this reference solver supports real integrals only")
    if core_correction is not None:
        if core_correction.shape != h.shape:
            raise ValueError("invalid core correction")
        h = h + core_correction
    if not torch.allclose(h,h.T) or not torch.allclose(overlap,overlap.T):
        raise ValueError("expected symmetric core and overlap")
    eigh = torch.linalg.eigh if execution is None else execution.eigh
    s,u = eigh(overlap)
    if torch.any(s <= 1e-10):
        raise ValueError("overlap must be positive definite")
    x = (u * s.rsqrt()) @ u.T
    def diagonalize(f):
        eps,c = eigh(x.T @ f @ x)
        c = x @ c
        occ = c[:, :electrons//2]
        return eps,c,2*occ@occ.T
    def fock(p):
        j,k=coulomb_exchange(eri,p)
        return h+j-.5*k
    p = diagonalize(h)[2] if initial_density is None else initial_density
    for step in range(1,max_iter+1):
        f = fock(p)
        eps,c,new = diagonalize(f)
        residual = torch.linalg.norm(x.T @ (f@p@overlap-overlap@p@f) @ x)
        if torch.linalg.norm(new-p) <= tolerance and residual <= tolerance:
            energy = torch.as_tensor(constant, dtype=h.dtype, device=h.device) + .5*(new*(h+fock(new))).sum()
            return SCFResult(energy,new,c,eps,residual,step)
        p = damping*p + (1-damping)*new
    raise RuntimeError("native RHF failed to converge")


def point_charge_nuclear_energy(positions, nuclear_charges, mm_positions, mm_charges):
    """QM-nuclear/MM-charge energy only, not electronic embedding integrals."""
    r = torch.cdist(positions,mm_positions)
    if torch.any(r == 0):
        raise ValueError("coincident point charges")
    return (nuclear_charges[:,None]*mm_charges[None,:]/r).sum()


@dataclass(frozen=True)
class ElectronicSheafResult:
    """Stationary fixed-chart state; energy components in Hartree."""
    energy: float
    electronic_energy: float
    sheaf_energy: float
    coupling_energy: float
    wavefunction: Tensor
    stalks: dict
    electronic_residual: float
    stalk_residual: float
    converged: bool
    history: tuple
    reason: str
    stability_minimum: float | None
    backend: str
    model: object = None

def coupled_active_space(source,representation,couplings,sources,*,target,backend="fci",native_kernel=None,
                         initial_stalks=None,max_iterations=100,electronic_tol=1e-8,stalk_tol=1e-9,
                         energy_tol=1e-10,state_tol=1e-8,sweeps=8,seed=0,max_nnz=1000000,
                         max_operator_elements=12000000,stability=True,dmrg_options=None):
    """Reciprocal spin-free electronic/sheaf block minimization.

    E = <psi|H0|psi> + 1/2 x^T K x - b^T x + sum_a x_a <psi|W_a|psi>.
    All energy quantities, including K,b,W, are in Hartree (stalk units
    caller-declared). Source is real orthonormal spatial IntegralColumns.
    coupling[cell] has shape (stalk_dim,norb,norb), real symmetric; absent
    entries mean explicit zero. Only active cells may couple directly.
    K,T,G and support are frozen during a stationary solve.

    fci uses an independent spin-sector determinant diagonalization;
    su2 uses the reduced native tree sweep; weighted uses native
    complementary operators. All three are audited against the original
    determinant Hamiltonian in <=6 spatial orbitals (bounded reference).
    DMRG rank is representation.resolution.rank. No global-minimum claim.
    """
    import math
    import numpy as np
    from scipy.sparse.linalg import cg
    from scipy.linalg import eigh,null_space
    from itertools import product
    from .topology_refinement import EnergeticSheafRepresentation
    from .compression.direct_integrals import IntegralColumns
    from .compression.benchmark_carbonic_anhydrase import fci_row
    from .compression.metal_benchmark import reference,matrix
    from .compression.spin_tree import orbital_site,balanced
    from .compression.state_transport import dense_tree_state
    from .compression.su2_dmrg import SU2TreeDMRG
    if not isinstance(source,IntegralColumns) or not isinstance(representation,EnergeticSheafRepresentation):raise TypeError("integral source and frozen energetic sheaf required")
    if backend not in ("fci","su2","weighted") or backend=="weighted" and native_kernel is None:raise ValueError("invalid electronic backend")
    if not 2<=source.n<=6 or max_iterations<1 or sweeps<1 or max_operator_elements<1 or not all(math.isfinite(v) and v>0 for v in (electronic_tol,stalk_tol,energy_tol,state_tol)):raise ValueError("invalid coupled solve controls or active-space size")
    if representation.resolution.precision!="float64":raise ValueError("audited coupled active space uses float64")
    if len(target)!=3 or any(not isinstance(v,int) for v in target):raise ValueError("integer target (N,2S,2M) required")
    N,S,M=target;n=source.n
    if not 0<N<=2*n or S<abs(M) or S>min(N,2*n-N) or (S-M)%2 or (N-S)%2:raise ValueError("invalid spin/particle target")
    h=source.h.detach().cpu().double()
    if h.shape!=(n,n) or source.h.is_complex() or not torch.isfinite(h).all() or not torch.allclose(h,h.T,rtol=0,atol=1e-12) or not math.isfinite(source.constant):raise ValueError("invalid one-electron integrals")
    K,off=representation.stiffness(max_nnz=max_nnz)
    if set(sources)!=set(off) or set(couplings)-representation.complex.active:raise ValueError("sources must cover stalks; coupling requires active cells")
    b=np.zeros(K.shape[0]);V={};x0=np.zeros_like(b)
    if initial_stalks is not None and set(initial_stalks)!=set(off):raise ValueError("initial stalk chart mismatch")
    for c,s in off.items():
        q=np.asarray(sources[c])
        if np.iscomplexobj(q) or q.shape!=(s.stop-s.start,) or not np.isfinite(q).all() or (c not in representation.complex.active and np.any(q)):raise ValueError("invalid stalk source")
        b[s]=q
        if initial_stalks is not None:
            v=np.asarray(initial_stalks[c])
            if np.iscomplexobj(v) or v.shape!=q.shape or not np.isfinite(v).all():raise ValueError("invalid initial stalk")
            x0[s]=v
        if c in couplings:
            W=np.asarray(couplings[c])
            if np.iscomplexobj(W) or W.shape!=(len(q),n,n) or not np.isfinite(W).all() or not np.allclose(W,W.transpose(0,2,1),rtol=0,atol=1e-12):raise ValueError("real symmetric spin-free coupling matrices required")
            for j,w in enumerate(W):
                if np.any(w):V[s.start+j]=np.array(w,dtype=float,copy=True)
    expected_dim=math.comb(n,(N+M)//2)*math.comb(n,(N-M)//2)
    if (len(V)+4)*expected_dim*expected_dim>max_operator_elements:raise ValueError("determinant audit workspace cap exceeded")
    row=fci_row(source,target)
    if not np.isfinite(row["g"]).all():raise ValueError("nonfinite two-electron integrals")
    _,ops,_,dim,_=reference(row)
    ids=ops["energy"].indices
    H0=ops["energy"].matrix.numpy()+float(source.constant)*np.eye(dim)
    spin2=ops["spin_residual"].matrix.numpy()
    ev,U=eigh(spin2);B=U[:,np.abs(ev)<1e-8]
    if not B.shape[1]:raise ValueError("target spin sector absent")
    if (len(V)+4)*dim*dim>max_operator_elements:raise ValueError("determinant audit workspace cap exceeded")
    W={j:matrix(ids,n,[(w[p,q],[(2*p+s,1),(2*q+s,0)]) for p,q,s in product(range(n),range(n),range(2))]).numpy() for j,w in V.items()}
    projected=B.T@H0@B;projected_W={j:B.T@w@B for j,w in W.items()}
    def linear(rhs):
        if not np.any(rhs):return np.zeros_like(rhs)
        y,info=cg(K,rhs,rtol=min(stalk_tol*.01,1e-12),atol=0.,maxiter=3000)
        if info or np.linalg.norm(K@y-rhs)>stalk_tol*max(1.,np.linalg.norm(rhs)):raise RuntimeError("coupled stalk linear solve failed")
        return y
    def heff(x):
        return H0+sum((x[j]*w for j,w in W.items()),np.zeros_like(H0))
    def moments(v):
        g=np.zeros_like(b)
        for j,w in W.items():g[j]=v@(w@v)
        return g
    model=None;tree=representation.resolution.tree
    if backend!="fci":
        tree=balanced(range(n)) if tree is None else tree
        kw=dict(dmrg_options or {})
        if set(kw)&{"cap","seed","native_kernel"}:raise ValueError("representation owns rank and backend")
        kw.setdefault("local_limit",512)
        if backend=="weighted":
            from .compression.weighted_complementary import WeightedSU2
            model=WeightedSU2([orbital_site()]*n,tree,target,representation.resolution.rank,seed=seed,native_kernel=native_kernel,**kw)
        else:model=SU2TreeDMRG([orbital_site()]*n,tree,target,representation.resolution.rank,seed=seed,**kw)
    def electronic(x):
        if backend=="fci":
            A=projected+sum((x[j]*w for j,w in projected_W.items()),np.zeros_like(projected))
            _,u=eigh(A,subset_by_index=(0,0))
            return B@u[:,0]
        shift=sum((x[j]*w for j,w in V.items()),np.zeros((n,n)))
        eff=IntegralColumns(h+torch.as_tensor(shift,dtype=h.dtype),source.diagonal,source.column,source.constant)
        model.history=[]
        if backend=="weighted":model.sweep(eff,sweeps=sweeps,tolerance=electronic_tol*.01)
        else:
            from .compression.benchmark_su2_dmrg import molecular
            terms,_=molecular(fci_row(eff,target))
            model.sweep(terms,sweeps=sweeps,tolerance=electronic_tol*.01)
        full=dense_tree_state(model,max_dim=4096)
        v=full[ids].detach().cpu().numpy()
        norm=np.linalg.norm(v)
        if abs(norm-1)>1e-8 or float(v@spin2@v)>1e-8:raise RuntimeError("electronic state left audited particle/spin sector")
        return v/norm
    x=linear(b) if initial_stalks is None else x0
    hist=[];old_energy=None;converged=False;reason="iteration limit"
    for it in range(max_iterations):
        v=electronic(x);g=moments(v)
        nxt=linear(b-g)
        ee=float(v@H0@v);es=float(.5*nxt@(K@nxt)-b@nxt);ec=float(nxt@g);total=ee+es+ec
        A=heff(nxt);lam=float(v@A@v)
        re=float(np.linalg.norm(A@v-lam*v));rx=float(np.linalg.norm(K@nxt-b+g))
        dx=float(np.linalg.norm(nxt-x));de=math.inf if old_energy is None else abs(total-old_energy)
        if not all(math.isfinite(t) for t in (ee,es,ec,total,re,rx,dx)):raise RuntimeError("nonfinite joint energy")
        hist.append(dict(iteration=it,electronic_energy=ee,sheaf_energy=es,coupling_energy=ec,energy=total,electronic_residual=re,stalk_residual=rx,stalk_change=dx,energy_change=None if old_energy is None else de))
        if old_energy is not None and total>old_energy+max(energy_tol*10,1e-12):
            reason="variational descent audit failed";x=nxt;break
        x=nxt
        if re<=electronic_tol and rx<=stalk_tol and dx<=state_tol and de<=energy_tol:
            converged=True;reason="audited reciprocal stationarity";break
        old_energy=total
    # Optional relaxed electronic Hessian on the tangent of the real unit
    # sphere after eliminating x. Negative curvature identifies a saddle,
    # but a nonnegative local Hessian does not certify the global minimum.
    minimum=None
    if stability and converged:
        u=B.T@v;Q=null_space(u[None,:])
        if Q.shape[1]:
            Y=B@Q;D=2*(Y.T@A@Y-lam*np.eye(Q.shape[1]))
            if W:
                J=np.zeros((len(b),Q.shape[1]))
                for j,w in W.items():J[j]=2*(v@w@Y)
                inv=np.column_stack([linear(j) for j in J.T])
                D-=J.T@inv
            minimum=float(eigh((D+D.T)*.5,subset_by_index=(0,0),eigvals_only=True)[0])
    psi=torch.zeros(4**n,dtype=torch.float64);psi[ids]=torch.as_tensor(v.copy())
    return ElectronicSheafResult(total,ee,es,ec,psi,{c:x[s].copy() for c,s in off.items()},re,rx,converged,tuple(hist),reason,minimum,backend,model)
