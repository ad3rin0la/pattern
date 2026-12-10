"""Optional SU(2) block-sparse DMRG-SCF/NEVPT2 through block2 and PySCF.

Native PERC MPS remains a separate fixed-Ms solver. This backend uses
external executable, process-global PySCF settings, and isolated scratch.
"""
from pathlib import Path
import shutil
import tempfile
import numpy as np

def su2_dmrg_reference(z,R,*,active,spin=0,charge=0,basis="def2-svp",
                       active_indices=None,bond_dim=256,threads=1,
                       memory_mb=2000,tolerance=1e-8,gradient=False,
                       dynamic="none",perturber_bond=128,executable=None):
    """Return spin-adapted external DMRG-SCF and optionally SC-NEVPT2.

    active=(norb,(nalpha,nbeta)); active_indices are zero-based MO indices.
    dynamic='rdm' for explicit high-order RDMs or 'compressed' for MPS
    perturber approximation. NEVPT2 gradients are not supplied here.
    Do not call concurrently in one process (global executable settings).
    """
    from pyscf import gto,scf,mcscf,mrpt,dmrgscf
    norb,ne=active
    if len(ne)!=2 or ne[0]-ne[1]!=spin or min(ne)<0 or max(ne)>norb or bond_dim<1 or threads<1 or memory_mb<1000:
        raise ValueError("invalid active space, spin or solver controls")
    if dynamic not in ("none","rdm","compressed") or (gradient and dynamic!="none"):
        raise ValueError("analytic gradients only for DMRG-SCF in this adapter")
    exe=shutil.which(executable or "block2main")
    if not exe:raise RuntimeError("block2main executable required")
    mol=gto.M(atom=[(int(a),tuple(r)) for a,r in zip(z,R)],unit="Bohr",
              basis=basis,charge=charge,spin=spin,verbose=0,max_memory=memory_mb)
    mf=(scf.ROHF(mol) if spin else scf.RHF(mol))
    mf.conv_tol=min(1e-10,tolerance);mf.kernel()
    if not mf.converged:raise RuntimeError("reference SCF failed")
    old={k:getattr(dmrgscf.settings,k,None) for k in ("BLOCKEXE","BLOCKEXE_COMPRESS_NEVPT","MPIPREFIX")}
    try:
        dmrgscf.settings.BLOCKEXE=exe
        dmrgscf.settings.BLOCKEXE_COMPRESS_NEVPT=exe
        dmrgscf.settings.MPIPREFIX=""
        with tempfile.TemporaryDirectory(prefix="perc-su2-") as tmp:
            mc=mcscf.CASSCF(mf,norb,tuple(ne))
            solver=dmrgscf.DMRGCI(mol,maxM=bond_dim,tol=tolerance*.1)
            solver.runtimeDir=tmp;solver.scratchDirectory=tmp
            solver.threads=threads;solver.memory=max(1,memory_mb//1000)
            # StackBlock-compatible block2 input defaults to spin adaptation.
            solver.spin=spin
            mc.fcisolver=solver;mc.conv_tol=tolerance
            mc.canonicalization=True;mc.natorb=True
            mo=None
            if active_indices is not None:
                if len(active_indices)!=norb or len(set(active_indices))!=norb or min(active_indices)<0 or max(active_indices)>=mf.mo_coeff.shape[1]:
                    raise ValueError("invalid explicit active orbital selection")
                mo=mc.sort_mo(list(active_indices),base=0)
            mc.kernel(mo_coeff=mo)
            if not mc.converged:raise RuntimeError("DMRG-SCF orbital optimization failed")
            e=float(mc.e_tot);de=0.;g=None
            if dynamic!="none":
                pt=mrpt.NEVPT(mc)
                if dynamic=="compressed":pt=pt.compress_approx(maxM=perturber_bond)
                de=float(pt.kernel())
            if gradient:g=np.asarray(mc.nuc_grad_method().kernel(),dtype=float)
            if not np.isfinite(e+de) or (g is not None and not np.isfinite(g).all()):
                raise RuntimeError("nonfinite external reference")
            # All scratch-dependent work must complete before returning.
            return dict(energy=e+de,dmrg_scf=e,nevpt2=de,gradient=g,spin_target=spin,
                        bond_dim=bond_dim,backend="block2 SU2 via PySCF",
                        orbitals=np.array(mc.mo_coeff),active=active,dynamic=dynamic)
    finally:
        for k,v in old.items():setattr(dmrgscf.settings,k,v)
