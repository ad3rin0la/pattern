"""Independent checkpoint export test; not a carbonic anhydrase calculation."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

def test_checkpoint_to_physical_fcidump(tmp_path):
    pytest.importorskip("pyscf")
    from pyscf import gto,dft,lib
    from pyscf.tools import fcidump
    lib.num_threads(1)
    source=Path(__file__).resolve().parents[1]/"benchmarks"/"carbonic_anhydrase"/"export_embedded_cas.py"
    spec=importlib.util.spec_from_file_location("export_embedded_cas",source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    # Four H2 groups, with 4 occupied and 4 virtual STO-3G orbitals:
    # explicit 3+3 active space leaves one real occupied environment orbital.
    R=np.array([[0.,0.,i*3.+j*.74] for i in range(4) for j in (0,1)])
    mol=gto.M(atom=[("H",r) for r in R],unit="Angstrom",basis="sto-3g",verbose=0)
    mf=dft.RKS(mol);mf.xc="b3lyp";mf.grids.level=1;mf.conv_tol=1e-11;mf.chkfile=str(tmp_path/"rks.chk");mf.kernel()
    assert mf.converged
    path=tmp_path/"active.FCIDUMP"
    row=mod.export(mf.chkfile,[0,1,2],[4,5,6],path,expected_coords=R,expected_symbols=["H"]*8,grid_level=1)
    ints=fcidump.read(str(path),verbose=False)
    assert ints["NORB"]==6 and ints["NELEC"]==6 and not row["published_method_reproduced"]
    assert np.isfinite(row["embedding_offset_Ha"])
    assert np.allclose(row["full_dft_energy_Ha"],row["embedded_reference_dft_energy_Ha"]+row["embedding_offset_Ha"])
