"""Train transferable nonlinear embedding on physical molecular Hamiltonians.

Independent PySCF FCI references and dipole templates. Environmental
parameters are intentionally synthetic shared labels, NOT ab initio
polarization data. Train H2 and HeH+, hold out entire H4 family.
This tests orbital-count transfer and response gradients in a controlled
model, not chemical transfer of an experimentally fitted embedding.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from perc_cpu import isolate
isolate()
from tope.quantum.perc import (AdaptiveComplex,Representation,SpinSectorEmbedding,TransferableSheafCoupling,
    nonlinear_sheaf_active_space,fit_nonlinear_embedding)
from tope.quantum.perc.compression.direct_integrals import IntegralColumns
D=torch.double

def make(family,d):
    from pyscf import gto,scf,ao2mo,fci
    symbols={"H2":["H","H"],"HeH+":["He","H"],"H4":["H"]*4}[family]
    n=len(symbols);charge=int(family=="HeH+")
    R=np.zeros((n,3));R[:,2]=(np.arange(n)-(n-1)/2)*d
    mol=gto.M(atom=list(zip(symbols,R)),basis="sto-3g",unit="Bohr",charge=charge,spin=0,verbose=0)
    S=mol.intor("int1e_ovlp");e,U=np.linalg.eigh(S);X=(U*e**-.5)@U.T
    h=X.T@scf.hf.get_hcore(mol)@X;g=ao2mo.restore(1,ao2mo.kernel(mol,X),n)
    P=X.T@mol.intor("int1e_r",comp=3)[2]@X
    P=P/max(1.,np.linalg.norm(P,2))
    source=IntegralColumns.dense(h,g,mol.energy_nuc())
    sector=SpinSectorEmbedding(source,(mol.nelectron,0,0))
    # Physical covariant dipole template; environment is a controlled model.
    c=AdaptiveComplex.build(1);res=Representation(c,1,1,0,"float64","dmrg")
    features={(0,):torch.tensor([[d/3]],dtype=D)};templates={(0,):torch.tensor(P[None,None],dtype=D)}
    # Smooth analytic shared target, identical across chemical families.
    amp=.075+.02*d/3;quartic=.55+.05*d/3;beta=.12
    b=.25;K=1.4
    def objective(x):
        H=h+(x+.5*beta*x*x)*amp*P
        e,_=fci.direct_spin0.kernel(H,g,n,mol.nelectron,ecore=mol.energy_nuc(),tol=1e-12)
        return float(e)+.5*K*x*x-b*x+.25*quartic*x**4
    ref=minimize_scalar(objective,bounds=(-1,1),method="bounded",options={"xatol":1e-10})
    if not ref.success:raise RuntimeError("independent FCI reference failed")
    return dict(group=family,dist=d,sector=sector,res=res,features=features,templates=templates,
       labels=dict(energy=float(ref.fun),stalks={(0,):np.array([ref.x])},W={(0,):amp*P[None]},quartic={(0,):np.array([quartic])},beta={(0,):np.array([beta])}))

def evaluate(model,row):
    W,q,be=model(row["features"],row["templates"])
    out=nonlinear_sheaf_active_space(row["sector"],row["res"],{(0,):1},{},{(0,):torch.tensor([[1.4]],dtype=D)},
       {(0,):torch.tensor(1.,dtype=D)},{(0,):torch.tensor([.25],dtype=D)},W,q,be)
    return {**out,"W":W,"quartic":q,"beta":be}

def run(steps):
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1);torch.manual_seed(29)
    train=[make(f,d) for f in ("H2","HeH+") for d in (1.4,2.0,2.8)]
    test=[make("H4",d) for d in (1.7,2.4)]
    model=TransferableSheafCoupling(1,1,width=8,coupling_scale=.2)
    start=time.perf_counter()
    fit=fit_nonlinear_embedding(model,train,evaluate,steps=steps,lr=.02,heldout_groups=("H4",),loss_weights={"energy":1.,"stalks":1.,"W":10.,"quartic":1.,"beta":1.})
    seconds=time.perf_counter()-start
    rows=[]
    for row in test:
        with torch.no_grad():out=evaluate(model,row)
        a=out["result"];labels=row["labels"]
        err=abs(float(a.energy)-labels["energy"]);xe=abs(float(a.stalk_state[0])-float(labels["stalks"][(0,)][0]))
        rows.append(dict(family=row["group"],distance_bohr=row["dist"],orbitals=row["sector"].n,energy_error_Ha=err,stalk_error=xe,
             operator_error=float(torch.linalg.norm(out["W"][(0,)]-torch.as_tensor(labels["W"][(0,)]))),electronic_residual=a.electronic_residual,
             stalk_residual=a.stalk_residual,stable_minimum=a.stability_minimum,within_tolerance=bool(err<=1e-3 and xe<=.01)))
    return dict(scope="physical molecular Hamiltonians; illustrative analytic environment coefficients; independent FCI minimized labels",training_groups=fit["training_groups"],
       heldout_groups=["H4"],training_rows=len(train),loss_initial=fit["loss"][0],loss_final=fit["loss"][-1],training_seconds=seconds,heldout=rows),model

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=120);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r,model=run(a.steps);s=json.dumps(r,indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n");torch.save(model.state_dict(),a.output.with_suffix(".pt"))
