"""Independent counterpoise fragment references, in eV and angstrom.

All subsets retain the full parent basis (ghost centers move with atoms).
Finite differences re-solve the whole electronic problem, including ghosts.
Subset spin and active-space selection are explicit user responsibilities.
"""
from itertools import combinations
import numpy as np
import torch
from .global_cumulants import mobius_increments

HA=27.211386245988

def molecular_reference(z,R,active_sites,*,basis="6-31g",method="mp2",charge=0,spin=0,
                        field=None,active=None,dmrg_factory=None,conv_tol=1e-10):
    from pyscf import gto,scf,mp,cc,mcscf,mrpt
    from pyscf.data.elements import ELEMENTS
    R=np.asarray(R,dtype=float);ids=set(active_sites)
    if not ids:return 0.
    atoms=[(int(a) if i in ids else "ghost-"+ELEMENTS[int(a)],tuple(r)) for i,(a,r) in enumerate(zip(z,R))]
    mol=gto.M(atom=atoms,basis=basis,unit="Angstrom",charge=charge,spin=spin,verbose=0)
    mf=scf.RHF(mol) if spin==0 else scf.ROHF(mol)
    mf.conv_tol=conv_tol
    if field is not None:
        # Energy in atomic units, electric field in atomic units, fixed origin.
        f=np.asarray(field,dtype=float)
        if f.shape!=(3,):raise ValueError("field vector required")
        h=mf.get_hcore()+np.einsum("x,xij->ij",f,mol.intor_symmetric("int1e_r",comp=3))
        nuclear=-np.dot(f,np.einsum("i,ij->j",mol.atom_charges(),mol.atom_coords()))
        en=mf.energy_nuc()+nuclear
        mf.get_hcore=lambda *args:h;mf.energy_nuc=lambda *args:en
    mf.kernel()
    if not mf.converged:raise RuntimeError("SCF failed")
    if method=="rhf":e=mf.e_tot
    elif method=="mp2":
        if spin:raise ValueError("pilot MP2 closed shell only")
        m=mp.MP2(mf);m.kernel();e=m.e_tot
    elif method in ("ccsd","ccsd(t)"):
        if spin:raise ValueError("pilot CCSD closed shell only")
        m=cc.CCSD(mf);m.conv_tol=conv_tol;m.kernel()
        if not m.converged:raise RuntimeError("CCSD failed")
        e=m.e_tot+(m.ccsd_t() if method=="ccsd(t)" else 0.)
    elif method in ("casscf","nevpt2","dmrg-scf","dmrg-nevpt2"):
        if active is None:raise ValueError("explicit active-space (norb, nelec, optional 1-based MO indices) required")
        no,ne=active[:2]
        m=mcscf.CASSCF(mf,no,ne)
        if method.startswith("dmrg"):
            if dmrg_factory is None:raise ValueError("configured external DMRG solver factory required")
            m.fcisolver=dmrg_factory(mol)
        else:m.fix_spin_(shift=.5,ss=(spin/2)*(spin/2+1))
        m.conv_tol=conv_tol
        mo=m.sort_mo(active[2]) if len(active)>2 else None
        m.kernel(mo)
        if not m.converged:raise RuntimeError("CASSCF failed")
        e=m.e_tot
        if method.endswith("nevpt2"):e+=mrpt.NEVPT(m).kernel()
    else:raise ValueError("unknown method")
    if not np.isfinite(e):raise RuntimeError("nonfinite energy")
    return float(e)*HA

def counterpoise_expansion(z,R,groups,*,method="mp2",basis="6-31g",subset_options=None,field=None,max_order=6):
    """Full-parent-basis many-body counterpoise increments, no relaxed fragments."""
    if sorted(i for g in groups for i in g)!=list(range(len(z))) or any(not g for g in groups):raise ValueError("fragment partition required")
    vals={():0.}
    for k in range(1,min(len(groups),max_order)+1):
        for s in combinations(range(len(groups)),k):
            kw={} if subset_options is None else subset_options(s)
            vals[s]=molecular_reference(z,R,[i for j in s for i in groups[j]],basis=basis,method=method,field=field,**kw)
    return mobius_increments(vals)

def counterpoise_jets(z,R,groups,*,step=.002,forces=True,field_step=None,axis=0,**kw):
    """Independent finite-difference coefficient forces and field responses.

    Field derivatives: -dE/dF, -d²E/dF², -d³E/dF³ and -d⁴E/dF⁴.
    Units eV/(atomic-unit field)^n, not atomic-unit polarizability.
    Fixed stencil and field origin; check step convergence externally.
    """
    if step<=0 or (field_step is not None and field_step<=0):raise ValueError("positive steps required")
    R=np.asarray(R,dtype=float);e=counterpoise_expansion(z,R,groups,**kw)
    out={s:dict(energy=v,forces=np.zeros_like(R) if forces else None) for s,v in e.items()}
    if forces:
        for i in range(len(R)):
            for a in range(3):
                d=np.zeros_like(R);d[i,a]=step
                p=counterpoise_expansion(z,R+d,groups,**kw);m=counterpoise_expansion(z,R-d,groups,**kw)
                for s in e:out[s]["forces"][i,a]=-(p[s]-m[s])/(2*step)
    if field_step is not None:
        h=field_step;f=np.eye(3)[axis]*h
        v={0:e}
        for j in (-2,-1,1,2):v[j]=counterpoise_expansion(z,R,groups,field=j*f,**kw)
        for s in e:
            a,b,c,d,g=[v[j][s] for j in (-2,-1,0,1,2)]
            out[s]["response"]=np.array([-(d-b)/(2*h),-(d-2*c+b)/h**2,-(g-2*d+2*b-a)/(2*h**3),-(g-4*d+6*c-4*b+a)/h**4])
    return out


def block2_factory(executable,*,bond_dim=256,threads=1,memory_gb=4,scratch=None):
    """Configure optional installed PySCF dmrgscf + block2 executable.

    Use an isolated process/scratch per dataset worker. No silent FCI
    substitution when the requested DMRG executable is unavailable.
    """
    import os,shutil,tempfile
    if not os.path.isfile(executable):
        executable=shutil.which(executable)
    if not executable or not os.access(executable,os.X_OK):raise ValueError("block2 executable unavailable")
    from pyscf import dmrgscf
    from pyscf.dmrgscf import settings
    settings.BLOCKEXE=executable
    settings.MPIPREFIX=''
    def factory(mol):
        solver=dmrgscf.DMRGCI(mol,maxM=bond_dim,tol=1e-8)
        solver.threads=threads;solver.memory=memory_gb;solver.spin=mol.spin
        solver.runtimeDir=tempfile.mkdtemp(prefix="perc-dmrg-",dir=scratch)
        solver.scratchDirectory=solver.runtimeDir
        return solver
    return factory
