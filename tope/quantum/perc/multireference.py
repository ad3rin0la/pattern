"""Optional external multireference dynamic correlation and relativistic operators.

PySCF NEVPT2 is strongly contracted; X2C is scalar spin-free here.
No claim of native relativistic integrals or two-electron SOC.
"""
import numpy as np
from .metal_reference import reference_energy

def multireference_energy(z,R,*,active,charge=0,spin=0,basis="def2-svp",
                          mo_coeff=None,dynamic=True,scalar_x2c=False,
                          tolerance=1e-9):
    from pyscf import gto,scf,mcscf,mrpt,fci
    mol=gto.M(atom=[(int(a),tuple(r)) for a,r in zip(z,R)],unit="Bohr",
              basis=basis,charge=charge,spin=spin,verbose=0)
    mf=scf.ROHF(mol) if spin else scf.RHF(mol)
    if scalar_x2c:mf=mf.sfx2c1e()
    mf.conv_tol=tolerance;mf.max_cycle=200;mf.kernel()
    if not mf.converged:
        mf=mf.newton();mf.kernel()
    if not mf.converged:raise RuntimeError("reference SCF failed")
    norb,nelec=active
    if not isinstance(nelec,tuple) or nelec[0]-nelec[1]!=spin:
        raise ValueError("active electron sector must match requested spin")
    mc=mcscf.CASSCF(mf,norb,nelec)
    mc.fix_spin_(shift=.5,ss=(spin/2)*(spin/2+1))
    mc.conv_tol=tolerance;mc.kernel(mo_coeff=mo_coeff)
    if not mc.converged:raise RuntimeError("CASSCF failed")
    ss=float(mc.fcisolver.spin_square(mc.ci,norb,nelec)[0])
    if abs(ss-(spin/2)*(spin/2+1))>1e-5:raise RuntimeError("spin target not attained")
    corr=float(mrpt.NEVPT(mc).kernel()) if dynamic else 0.
    if not np.isfinite(corr):raise RuntimeError("nonfinite dynamic correlation")
    return dict(energy=float(mc.e_tot)+corr,casscf=float(mc.e_tot),nevpt2=corr,
                spin_squared=ss,solver=mc,scalar_x2c=scalar_x2c)

def spin_orbit_one_body(orbital_angular,*,strength=1.):
    """Construct sum_i L_i tensor sigma_i/2 in interleaved spin order.

    orbital_angular must be three Hermitian matrices in a common
    orthonormal basis; strength in hartree if matrices are dimensionless.
    This is a model L.S term, not an ab initio SOC integral generator.
    """
    L=np.asarray(orbital_angular,dtype=complex)
    if L.ndim!=3 or L.shape[0]!=3 or L.shape[1]!=L.shape[2] or not np.allclose(L,L.conj().transpose(0,2,1)):
        raise ValueError("three Hermitian angular momentum matrices required")
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    return .5*strength*sum(np.kron(l,s) for l,s in zip(L,pauli))

def state_interaction(energies,soc):
    """Diagonalize supplied many-electron SOC matrix plus spin-free energies."""
    e=np.asarray(energies,dtype=float);v=np.asarray(soc,dtype=complex)
    if e.ndim!=1 or v.shape!=(len(e),len(e)) or not np.allclose(v,v.conj().T) or not np.isfinite(v).all() or not np.isfinite(e).all():
        raise ValueError("finite Hermitian state interaction required")
    return np.linalg.eigh(np.diag(e)+v)
