"""Minimal-basis H2 exact static field response; independent Gaussian dipole integrals."""
import math,json
from pathlib import Path
from itertools import product
import numpy as np
import torch
# standalone prior reference implementation is copied into this package by release.
try:from .h2_reference import operators,jw
except ImportError:from perc_variational.molecular_benchmark import operators,jw
from .resource_extensions import exact_cartesian_response,response_subspaces
D=torch.float64

def dipole(R):
    ex=np.array([3.42525091,.62391373,.16885540]);co=np.array([.15432897,.53532814,.44463454])*(2*ex/math.pi)**.75
    x=np.array([-R/2,R/2]);S=np.zeros((2,2));Dmat=S.copy()
    for i,j,a,b in product(range(2),range(2),range(3),range(3)):
        aa,bb=ex[a],ex[b];p=aa+bb;P=(aa*x[i]+bb*x[j])/p;v=co[a]*co[b]*(math.pi/p)**1.5*math.exp(-aa*bb/p*(x[i]-x[j])**2);S[i,j]+=v;Dmat[i,j]+=P*v
    val,U=np.linalg.eigh(S);T=(U/np.sqrt(val))@U.T;Dmat=T.T@Dmat@T;a=[jw(4,k) for k in range(4)];return sum(Dmat[i,j]*a[2*i+s].T@a[2*j+s] for i,j,s in product(range(2),repeat=3))

def run():
    rows=[];axis=torch.tensor([1.,2.,3.],dtype=D);axis=axis/axis.norm()
    for R in (1.4,2.5,4.,6.):
        H,ops=operators(R);idx=[3,6,9,12];H=torch.tensor(H[np.ix_(idx,idx)],dtype=D);S=torch.tensor(ops['spin_residual'][np.ix_(idx,idx)],dtype=D);v,U=torch.linalg.eigh(S);B=U[:,v.abs()<1e-9];H=B.T@H@B;Dop=B.T@torch.tensor(dipole(R)[np.ix_(idx,idx)],dtype=D)@B;V=axis[:,None,None]*Dop
        tol={1:1e-8,2:1e-6,3:1e-6,4:1e-4};c,ref,meta=response_subspaces(H,V,tol);selected=next(r for r in c if r['feasible']);row=dict(R_bohr=R,full_spin_dimension=len(H),selected=selected,all=c,alpha_parallel=float(-torch.einsum('ij,i,j',ref[2],axis,axis)),gamma_parallel=float(-torch.einsum('ijkl,i,j,k,l',ref[4],axis,axis,axis,axis)),meta=meta);rows.append(row);print(json.dumps(row),flush=True)
    return rows
if __name__=='__main__':
    torch.set_num_threads(1);Path(__file__).with_name('h2_response_results.json').write_text(json.dumps(run(),indent=2)+'\n')
