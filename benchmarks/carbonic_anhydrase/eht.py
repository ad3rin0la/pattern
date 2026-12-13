"""Extended Huckel orbital diagnostic, NOT a correlated or total-energy PES."""
import numpy as np,sys
from pathlib import Path
from rdkit import Chem,rdBase
from rdkit.Chem import rdEHTTools
from rdkit.Geometry import Point3D
from geometry import read_xyz,write_csv
from scipy.linalg import eigh
root=Path(__file__).parent
el,X=read_xyz(sys.argv[1]);rows=[];atoms=[]
for i,x in enumerate(X):
 m=Chem.RWMol()
 for a in el:m.AddAtom(Chem.Atom(str(a)))
 # +1 inferred from Zn2+ and one carboxylate; all other groups neutral at reactant.
 m.GetAtomWithIdx(136).SetFormalCharge(2);m.GetAtomWithIdx(18).SetFormalCharge(-1)
 c=Chem.Conformer(len(el))
 for k,r in enumerate(x):c.SetAtomPosition(k,Point3D(*r))
 m.AddConformer(c);m=m.GetMol();m.UpdatePropertyCache(strict=False)
 ok,r=rdEHTTools.RunMol(m,keepOverlapAndHamiltonianMatrices=True);assert ok and r.numElectrons==472
 q=r.GetAtomicCharges();eps=r.GetOrbitalEnergies();n=r.numElectrons//2
 H=r.GetHamiltonian();S=r.GetOverlapMatrix();H=H+H.T-np.diag(H.diagonal());S=S+S.T-np.diag(S.diagonal())
 ev=eigh(H,S,eigvals_only=True);err=np.max(abs(ev-eps));assert err<1e-3,err
 row=dict(frame=i,orbitals=r.numOrbitals,electrons=r.numElectrons,HOMO_eV=float(eps[n-1]),LUMO_eV=float(eps[n]),gap_eV=float(eps[n]-eps[n-1]),charge_sum=float(q.sum()),eigenvalue_check_eV=float(err))
 for a in [137,142,141,159,160,147,149,103,19]:row[f'q_{a}_e']=float(q[a-1])
 rows.append(row);atoms.extend(dict(frame=i,atom=k+1,element=a,mulliken_charge_e=float(q[k])) for k,a in enumerate(el));print(row,flush=True)
 np.savez_compressed(root/f'eht_{i:02d}.npz',H_eV=H,S=S,orbital_energies_eV=eps,charges=q,coordinates_A=x,elements=el,charge=1)
write_csv(root/'eht_orbitals.csv',rows);write_csv(root/'eht_charges.csv',atoms)
