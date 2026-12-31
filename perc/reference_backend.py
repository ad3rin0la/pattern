"""Optional PySCF electronic reference backend and method-independent gradients.

All geometry/energy units: bohr/hartree. spin is 2 Ms. No silent fallback
from a failed analytic derivative to finite differences.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class QuantumResult:
    energy: float
    scf: object
    solver: object
    method: str
    spin_squared: object
    gradient: object = None

def reference_energy(z, R, *, charge=0, spin=0, basis="def2-svp",
                     method="uhf", ecp=None, active=None, mo_coeff=None,
                     mm_positions=None, mm_charges=None, cell=None,
                     rcut_ewald=None, rcut_hcore=None, gradient=False,
                     tolerance=1e-10, max_cycle=200, initial_density=None):
    """PySCF adapter. Active=(norb, (nalpha, nbeta)); supply ordered MOs
    to select nondefault active orbitals. For correlated periodic embedding
    and correlated MM gradients, use a separately validated method instead.
    """
    from pyscf import gto, scf, cc, mp, mcscf, qmmm
    R=np.asarray(R,dtype=float)
    if R.shape!=(len(z),3) or not np.isfinite(R).all():
        raise ValueError("invalid geometry")
    if int(spin)!=spin or spin<0 or int(charge)!=charge:
        raise ValueError("invalid charge/spin")
    method=method.lower()
    allowed=("uhf","rohf","rhf","ump2","uccsd","ccsd","casci","casscf")
    if method not in allowed: raise ValueError("unsupported method")
    if cell is not None and method not in ("uhf","rhf","rohf"):
        raise NotImplementedError("correlated periodic embedding not validated")
    if method in ("rhf","ccsd") and spin!=0:
        raise ValueError("restricted closed-shell method requires spin=0")
    mol=gto.M(atom=[(int(a),tuple(r)) for a,r in zip(z,R)],unit="Bohr",
              basis=basis,ecp=ecp or {},charge=charge,spin=spin,verbose=0)
    if method in ("rhf","ccsd") or (method in ("casci","casscf") and spin==0):
        mf=scf.RHF(mol)
    elif method in ("rohf","casci","casscf"):
        mf=scf.ROHF(mol)
    else:
        mf=scf.UHF(mol)
    if (mm_positions is None)!=(mm_charges is None):
        raise ValueError("MM coordinates and charges required together")
    if cell is not None and mm_positions is None:
        raise ValueError("periodic embedding requires explicit MM arrays")
    if mm_positions is not None:
        M=np.asarray(mm_positions,dtype=float);q=np.asarray(mm_charges,dtype=float)
        if M.shape!=(len(q),3) or q.ndim!=1 or not np.isfinite(M).all() or not np.isfinite(q).all():
            raise ValueError("invalid embedding")
        if cell is None:
            mf=qmmm.mm_charge(mf,M,q,unit="Bohr")
        else:
            from pyscf.qmmm.pbc.itrf import add_mm_charges
            a=np.asarray(cell,dtype=float)
            if a.shape!=(3,3) or abs(np.linalg.det(a))<1e-10 or abs(charge+q.sum())>1e-8:
                raise ValueError("periodic embedding requires nonsingular neutral cell")
            mf=add_mm_charges(mf,M,a,q,rcut_ewald=rcut_ewald,
                              rcut_hcore=rcut_hcore,unit="Bohr")
    mf.conv_tol=tolerance;mf.max_cycle=max_cycle
    mf.kernel(dm0=initial_density)
    if not mf.converged:
        # Newton fallback preserves the method and starts from the failed
        # iterate. For state-specific work supply an audited target density.
        if cell is not None:
            raise RuntimeError("periodic SCF did not converge")
        dm=mf.make_rdm1()
        mf=mf.newton()
        mf.max_cycle=max_cycle
        mf.kernel(dm0=dm)
    if not mf.converged: raise RuntimeError("SCF did not converge")
    solver=mf
    if method in ("ump2","uccsd","ccsd"):
        solver=mp.MP2(mf) if method=="ump2" else cc.CCSD(mf)
        solver.kernel()
        if hasattr(solver,"converged") and not solver.converged:
            raise RuntimeError("correlated solver did not converge")
    if method in ("casci","casscf"):
        if active is None: raise ValueError("explicit active space required")
        solver=(mcscf.CASCI if method=="casci" else mcscf.CASSCF)(mf,*active)
        solver.kernel(mo_coeff=mo_coeff)
        if hasattr(solver,"converged") and not solver.converged:
            raise RuntimeError("active-space solver did not converge")
    g=None
    if gradient:
        if mm_positions is not None:
            raise NotImplementedError("use total-energy finite differences for embedded gradients")
        g=np.asarray(solver.nuc_grad_method().kernel(),dtype=float)
        if not np.isfinite(g).all(): raise RuntimeError("nonfinite gradient")
    ss=None
    if method in ("uhf","ump2","uccsd"):
        ss=float(mf.spin_square()[0]) # reference determinant, not correlated S^2
    energy=float(solver.e_tot)
    if not np.isfinite(energy): raise RuntimeError("nonfinite electronic energy")
    return QuantumResult(energy,mf,solver,method,ss,g)

def nuclear_gradient(energy_fn, positions, *, step=1e-3, refine=True):
    """Central differences of a fully reoptimized scalar energy callback.

    Returns gradient and estimated discretization error in hartree/bohr.
    Richardson refinement does not detect root flipping or SCF noise.
    The caller must enforce the same electronic root at every displacement.
    """
    R=np.array(positions,dtype=float,copy=True)
    if R.ndim!=2 or R.shape[1]!=3 or not np.isfinite(R).all() or not np.isfinite(step) or step<=0:
        raise ValueError("invalid geometry or step")
    def evaluate(x):
        e=float(energy_fn(x))
        if not np.isfinite(e): raise RuntimeError("nonfinite energy")
        return e
    def central(h):
        g=np.zeros_like(R)
        for i,j in np.ndindex(R.shape):
            d=np.zeros_like(R);d[i,j]=h
            g[i,j]=(evaluate(R+d)-evaluate(R-d))/(2*h)
        return g
    coarse=central(step)
    if not refine: return coarse,None
    fine=central(step/2)
    return (4*fine-coarse)/3,np.abs(fine-coarse)/3

def pyscf_reference(z,R,*,method="rhf",forces=True,charge=0,spin=0,**options):
    """Common PERC angstrom/eV adapter for external reference solvers."""
    import torch
    from .solver import SolverResult,HA
    from .integrals import BOHR_PER_ANGSTROM
    x=R.detach().cpu().double().numpy()*BOHR_PER_ANGSTROM
    # Embedded coordinates in the original backend are atomic units.
    r=reference_energy(z.tolist(),x,method=method,charge=charge,spin=spin,gradient=forces,**options)
    f=None if r.gradient is None else torch.from_numpy(-r.gradient)*HA*BOHR_PER_ANGSTROM
    return SolverResult(torch.tensor(r.energy*HA,dtype=torch.float64),f,method,"pyscf",
                        "absolute electronic energy plus nuclear repulsion; "+str(options.get("basis","def2-svp")),
                        dict(spin_squared=r.spin_squared))
