"""Geometry and one-electron extended Huckel Hamiltonian rank diagnostics; no correlated solver."""
import numpy as np,sys,json
from pathlib import Path
from scipy.linalg import eigh,svd
from geometry import read_xyz,write_csv
root=Path(__file__).parent
out={};rows=[]
for name,path in [('full',sys.argv[1]),('qm',sys.argv[2])]:
 e,x=read_xyz(path);D=(x-x[0]).reshape(10,-1);u,s,v=svd(D,full_matrices=False);tot=np.sum(s*s)
 for k in range(1,10):
  y=(u[:,:k]*s[:k])@v[:k];err=(D-y).reshape(x.shape);rows.append(dict(system=name,rank=k,variance_retained=float(np.sum(s[:k]**2)/tot),rms_atom_A=float(np.sqrt(np.mean(np.sum(err**2,axis=-1)))),max_atom_A=float(np.max(np.linalg.norm(err,axis=-1)))))
 out[name]=dict(singular_values_A=s.tolist(),endpoint_rms_A=float(np.sqrt(np.mean(np.sum((x[-1]-x[0])**2,axis=-1)))))
write_csv(root/'geometry_rank.csv',rows)
# Symmetric orthogonalization, same nominal AO order. AO centers move: this is
# a matrix representation diagnostic, not gauge-aligned orbital dynamics.
D=[];spectra=[]
for i in range(10):
 d=np.load(root/f'eht_{i:02d}.npz');S=d['S'];H=d['H_eV'];s,U=eigh(S);assert s.min()>0;X=(U*s**-.5)@U.T;F=X@H@X;D.append(F);spectra.append(np.linalg.eigvalsh(F));
D=np.array(D);D-=D[0].copy();u,s,v=svd(D.reshape(10,-1),full_matrices=False);tot=np.sum(s*s);rows=[]
for k in range(1,10):
 y=((u[:,:k]*s[:k])@v[:k]).reshape(D.shape);err=D-y;rows.append(dict(rank=k,variance_retained=float(np.sum(s[:k]**2)/tot),max_frame_frobenius_error_eV=float(max(np.linalg.norm(a) for a in err)),max_frame_spectral_error_eV=float(max(np.max(abs(np.linalg.eigvalsh(a))) for a in err))))
write_csv(root/'eht_matrix_rank.csv',rows)
(root/'rank_summary.json').write_text(json.dumps(out,indent=2))
