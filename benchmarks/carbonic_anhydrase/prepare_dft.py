"""UNEXECUTED prerequisite for paper reproduction: B3LYP/pcseg-1 and IBO partition.
Does not implement projective embedding, fragment HF/MP2 FNO or CASCI."""
import argparse,json
from pathlib import Path
import numpy as np
from geometry import read_xyz

def main():
 from pyscf import gto,dft,lo,lib
 p=argparse.ArgumentParser();p.add_argument('xyz');p.add_argument('--charge',type=int,required=True);p.add_argument('--focus',nargs=3,type=int,required=True);p.add_argument('--frames',nargs='+',type=int,default=list(range(10)));p.add_argument('--threads',type=int,default=8);p.add_argument('--memory-mb',type=int,default=16000);p.add_argument('--output',default='dft_preparation');a=p.parse_args()
 lib.num_threads(a.threads);el,X=read_xyz(a.xyz);out=Path(a.output);out.mkdir(exist_ok=True);records=[]
 for i in a.frames:
  mol=gto.M(atom=[(str(e),tuple(r)) for e,r in zip(el,X[i])],unit='Angstrom',charge=a.charge,spin=0,basis='pcseg-1',max_memory=a.memory_mb,verbose=4)
  mf=dft.RKS(mol);mf.xc='b3lyp';mf.conv_tol=1e-9;mf.max_cycle=150;mf.chkfile=str(out/f'{i:02d}.chk');mf.kernel()
  if not mf.converged:raise RuntimeError(f'Frame {i}: DFT SCF not converged')
  occ=mf.mo_coeff[:,mf.mo_occ>0];C=lo.ibo.ibo(mol,occ);sl=mol.aoslice_by_atom();weights=np.array([abs(C[b:e]).sum(axis=0) for _,_,b,e in sl]);focus=np.array(a.focus)-1;rank=np.argsort(-weights[focus].sum(axis=0));selected=rank[:5];S=mf.get_ovlp();assert np.max(abs(C.T@S@C-np.eye(C.shape[1])))<1e-6
  np.savez_compressed(out/f'{i:02d}_orbitals.npz',ibo=C,rank=rank,weights=weights,selected=selected,focus=focus,overlap=S,ks_orbitals=mf.mo_coeff,ks_energies=mf.mo_energy,ks_occupations=mf.mo_occ)
  records.append(dict(frame=i,charge=a.charge,focus_1based=a.focus,DFT_energy_Eh=mf.e_tot,AO_count=mol.nao_nr(),occupied_count=occ.shape[1],fragment_count_by_max_assignment=int(np.isin(weights.argmax(axis=0),focus).sum()),selected_ibo_indices=selected.tolist()))
  (out/'dft_summary.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
