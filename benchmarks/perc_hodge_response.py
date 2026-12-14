"""Independent electronic, mechanical, ionic response controls.

Electronic: actual RHF AO/MO static independent-particle susceptibility
on H2O edge potential differences (not screened CPHF).
Mechanical: central spring Hessian on H2O coordinates.
Ionic: linearized concentration diffusion on a toy pore graph.
No enzyme reaction surface or actual membrane transport claim.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from perc_cpu import isolate
isolate()
from tope.quantum.perc import (AdaptiveComplex,ChainComplex,MatrixFreeHodge,HodgeOperator,PERCSolver,
    sparse_chain_reduce,Representation,fit_joint_topology_policy)
from tope.quantum.perc.hierarchical_response import spring_stiffness

def compare(K,b,c,k,*,omega=0.,damping=None,metrics=None):
    t=time.perf_counter()
    out=PERCSolver().solve_matrix_free_hodge_response(K,b,chain=c,rank=k,omega=omega,damping=damping,metrics=metrics)
    seconds=time.perf_counter()-t
    A=K.toarray() if sp.issparse(K) else np.asarray(K)
    d=np.zeros(len(A)) if damping is None else damping
    ref=np.linalg.solve(A+np.diag(-omega**2*np.ones(len(A))+1j*omega*d),b)
    err=float(np.linalg.norm(out["action"]-ref)/max(np.linalg.norm(ref),1e-30))
    if err>1e-7:raise RuntimeError("independent response comparison failed")
    return dict(relative_error=err,reconstruction=out["reconstruction_error"],seconds=seconds,
                sector_norms={a+"/"+b:float(np.linalg.norm(v)) for (a,b),v in out["blocks"].items()})

def run():
    from pyscf import gto,scf,lib
    lib.num_threads(1)
    R=np.array([[0.,0.,0.],[.9572,0.,0.],[-.239,.927,0.]])
    mol=gto.M(atom=list(zip(["O","H","H"],R)),unit="Angstrom",basis="sto-3g",verbose=0)
    mf=scf.RHF(mol);mf.conv_tol=1e-11;mf.kernel()
    if not mf.converged:raise RuntimeError("water SCF failed")
    S=mf.get_ovlp();e,U=np.linalg.eigh(S);sqrt=(U*np.sqrt(e))@U.T
    C=sqrt@mf.mo_coeff;occ=mf.mo_occ>0;gap=mf.mo_energy[~occ][None,:]-mf.mo_energy[occ][:,None]
    if np.any(gap<=0):raise RuntimeError("unstable gap")
    slices=mol.aoslice_by_atom()[:,2:];P=[]
    for a,b in slices:
        P.append(C[a:b,occ].T@C[a:b,~occ])
    edges=[(0,1),(0,2),(1,2)];X=np.stack([(P[j]-P[i]).ravel() for i,j in edges])
    chi=(X*(4/gap.ravel()))@X.T
    c=AdaptiveComplex.build(3,edges).chain_complex()
    # Static independent-particle susceptibility; ridge is explicit and
    # allows inverse action despite the circulation nullspace.
    K=np.linalg.inv(chi+.01*np.eye(3))
    electronic=compare(K,np.array([1.,.4,-.2]),c,1);electronic["SCF_energy_Ha"]=float(mf.e_tot);electronic["susceptibility_regularization"]=.01
    c3=ChainComplex([3*d for d in c.dims],{1:sp.kron(c.boundary(1),sp.eye(3),format="csr")})
    mechanical=compare(spring_stiffness(R,edges,[2.,2.,.5])+.5*sp.eye(9),np.arange(1.,10.),c3,0,omega=.15,damping=np.ones(9)*.1)
    n=12;g=AdaptiveComplex.build(n,[(i,i+1) for i in range(n-1)]+[(0,4),(4,8)]).chain_complex()
    B=g.boundary(1);K=B@sp.diags(np.linspace(.5,2,B.shape[1]))@B.T+sp.diags(np.linspace(.1,.3,n))
    ionic=compare(K,np.linspace(0,1,n),g,0,omega=.1,damping=np.ones(n)*.3)
    # Actual measured projected physical-response error and Betti error for
    # candidate supports; small control of the learned joint controller.
    rows=[];records=[]
    for n in (4,5,6):
        full=AdaptiveComplex.build(n,[(i,(i+1)%n) for i in range(n)]).chain_complex()
        ref=full.boundary(1);K=ref@ref.T+.4*sp.eye(n);b=np.arange(n,dtype=float)
        truth=np.linalg.solve(K.toarray(),b);beta=full.betti()[1]
        for closed in (False,True):
            edges=[(i,i+1) for i in range(n-1)]+([(0,n-1)] if closed else [])
            a=AdaptiveComplex.build(n,edges);rep=Representation(a,2,1,0,"float64","rhf")
            t=time.perf_counter();c=a.chain_complex();B=c.boundary(1);pred=np.linalg.solve((B@B.T+.4*sp.eye(n)).toarray(),b);err=float(np.linalg.norm(pred-truth));be=abs(c.betti()[1]-beta);elapsed=time.perf_counter()-t
            records.append((n,rep,[n],{"response":err},{"betti":float(be)},elapsed));rows.append(dict(n=n,closed=closed,response_error=err,betti_error=be,seconds=elapsed))
    policy=fit_joint_topology_policy([r for r in records if r[0]!=5])
    # n=5 is held out; use independent labels for acceptance.
    held=[r for r in records if r[0]==5]
    def find(rep):return next(x for x in held if x[1]==rep)
    selected,_,_=PERCSolver().optimize_representation([r[1] for r in held],lambda r:(None,find(r)[5],find(r)[3]),{"response":1e-8,"betti":0.},learned_model=policy,context=[5],topology_audit=lambda r,s:find(r)[4])
    scaling=[]
    for n in (32,128,512):
        g=AdaptiveComplex.build(n,[(i,i+1) for i in range(n-1)]).chain_complex()
        t=time.perf_counter();coarse,_,_,_,audit=sparse_chain_reduce(g,max_pairs=min(20,n-1))
        scaling.append(dict(sites=n,initial_dims=g.dims,coarse_dims=coarse.dims,pairs=len(audit["moves"]),peak_nnz=audit["peak_nnz"],seconds=time.perf_counter()-t))
    return dict(electronic=electronic,mechanical=mechanical,ionic=ionic,joint_training=rows,heldout_selected_cells=len(selected.complex.active),sparse_scaling=scaling)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=run();s=json.dumps(result,indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
