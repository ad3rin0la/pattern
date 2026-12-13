"""Export physical CAS(6,6) from converged RKS checkpoints.

Frozen-density DFT embedding in the full AO basis using 3 explicitly
selected occupied and 3 virtual KS orbitals. This is NOT the published
IBO/projector/FNO procedure. Never label this as paper reproduction.
Requires actual B3LYP checkpoints and independently specified orbitals.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def export(checkpoint,occupied,virtual,output,*,expected_coords,expected_symbols,xc="b3lyp",grid_level=3):
    from pyscf import scf,dft,ao2mo
    from pyscf.tools import fcidump
    mol,rec=scf.chkfile.load_scf(str(checkpoint))
    if mol.spin or len(occupied)!=3 or len(virtual)!=3 or len(set(occupied+virtual))!=6:raise ValueError("CAS(6,6) closed-shell selection required")
    if [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=list(expected_symbols) or not np.allclose(mol.atom_coords(unit="Angstrom"),expected_coords,atol=1e-7,rtol=0):raise ValueError("checkpoint geometry mismatch")
    C=np.asarray(rec["mo_coeff"]);occ=np.asarray(rec["mo_occ"])
    if C.ndim!=2 or max(occupied+virtual)>=C.shape[1] or min(occupied+virtual)<0 or not np.allclose(occ[occupied],2.) or not np.allclose(occ[virtual],0.):raise ValueError("invalid orbital occupations")
    mf=dft.RKS(mol);mf.xc=xc;mf.grids.level=grid_level;mf.mo_coeff=C;mf.mo_occ=occ;mf.mo_energy=rec["mo_energy"]
    S=mf.get_ovlp();h=mf.get_hcore();A=C[:,occupied+virtual]
    if not np.allclose(A.T@S@A,np.eye(6),atol=1e-7,rtol=0):raise ValueError("active orbitals not orthonormal")
    P=mf.make_rdm1(C,occ);PA=2*C[:,occupied]@C[:,occupied].T
    v=mf.get_veff(mol,P);va=mf.get_veff(mol,PA)
    # Check stationarity using the actual chosen functional/grid; checkpoint
    # e_tot alone does not prove convergence.
    F=h+v;res=np.linalg.norm(F@P@S-S@P@F)
    if res>1e-3:raise ValueError("checkpoint not stationary on requested grid")
    vemb=np.asarray(v-va);he=h+vemb
    h1=A.T@he@A;g=ao2mo.kernel(mol,A,compact=True)
    # Offset matches the DFT energy at the frozen reference density when the
    # embedded subsystem uses the SAME DFT functional, not CASCI/HF.
    efull=float(mf.energy_tot(dm=P,h1e=h,vhf=v))
    ea=float(np.einsum("ij,ji",PA,he)+va.ecoul+va.exc)
    offset=efull-ea
    fcidump.from_integrals(str(output),h1,g,6,6,nuc=0.,ms=0,tol=1e-13)
    centers=np.einsum("pi,xpq,qi->ix",A,mol.intor("int1e_r",comp=3),A)*0.529177210903
    return dict(embedding_method="frozen-density RKS potential difference; full AO basis; not published PbE/FNO",basis=str(mol.basis),
        active_orbital_definition=f"explicit zero-based KS occupied {occupied}, virtual {virtual}",energy_convention="embedded_active_hamiltonian_plus_separate_offset_Ha",
        embedding_offset_Ha=offset,orbital_centroids_A=centers.tolist(),checkpoint_sha256=sha(checkpoint),fcidump_sha256=sha(output),
        xc=xc,grid_level=grid_level,scf_commutator_norm=float(res),full_dft_energy_Ha=efull,embedded_reference_dft_energy_Ha=ea,
        published_method_reproduced=False)

def main():
    from geometry import read_xyz
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--full-xyz",required=True);p.add_argument("--qm-xyz",required=True)
    p.add_argument("--spec",required=True,help="JSON list of frame, checkpoint, occupied, virtual")
    p.add_argument("--output",type=Path,required=True);p.add_argument("--grid-level",type=int,default=3);a=p.parse_args()
    el,X=read_xyz(a.qm_xyz)
    if len(X)!=10 or len(el)!=178:raise ValueError("expected published capped QM trajectory")
    a.output.mkdir(parents=True,exist_ok=True);entries=[];spec=Path(a.spec);base=spec.parent
    import os
    for row in json.loads(spec.read_text()):
        i=int(row["frame"])
        if i not in range(10) or i in [e["frame"] for e in entries]:raise ValueError("invalid/duplicate frame")
        path=a.output/f"{i:02d}.FCIDUMP"
        meta=export(base/row["checkpoint"],list(row["occupied"]),list(row["virtual"]),path,expected_coords=X[i],expected_symbols=el,grid_level=a.grid_level)
        entries.append(dict(frame=i,fcidump=path.name,geometry_sha256=sha(a.qm_xyz),**meta))
    manifest=dict(doi="10.1021/acs.jctc.5c00022",full_xyz=os.path.relpath(a.full_xyz,a.output),qm_xyz=os.path.relpath(a.qm_xyz,a.output),
        frames=entries,scope="actual checkpoint-derived alternative embedding; not publication reproduction")
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

if __name__=="__main__":main()
