"""Independent PySCF chemical-family transfer experiment.

Predict omission error of separated, neutral, closed-shell fragments.
Train and calibrate on disjoint geometries; hold out entire HF and H2O
families. No acceptance on an out-of-domain input. PySCF STO-3G labels,
not guaranteed native-basis transfer or coverage across chemical families.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from perc_cpu import isolate
isolate()
from tope.quantum.perc import AdaptiveComplex,LogRidge,electronic_features

HA=27.211386245988
BOHR_PER_A=1.8897261254578281
SYSTEMS={
 "H2":([1,1],[[0,0,0],[.74,0,0]]),
 "He":([2],[[0,0,0]]),
 "LiH":([3,1],[[0,0,0],[1.60,0,0]]),
 "HF":([9,1],[[0,0,0],[.917,0,0]]),
 "water":([8,1,1],[[0,0,0],[.9572,0,0],[-.239, .927,0]])
}

def calculate(z,R):
    from pyscf import gto,scf
    mol=gto.M(atom=list(zip(z,np.asarray(R).tolist())),unit="Angstrom",basis="sto-3g",charge=0,spin=0,verbose=0)
    mf=scf.RHF(mol);mf.conv_tol=1e-11;e=mf.kernel()
    if not mf.converged:raise RuntimeError("SCF failed")
    f=-np.asarray(mf.nuc_grad_method().kernel())*HA*BOHR_PER_A
    return torch.tensor(e*HA,dtype=torch.double),torch.tensor(f,dtype=torch.double),torch.from_numpy(mf.make_rdm1()).double()

def sample(family,d,angle):
    z,r=SYSTEMS[family];r=np.asarray(r,float)
    c,s=np.cos(angle),np.sin(angle);rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    R=torch.from_numpy(np.concatenate((r,r@rot.T+[d,0.,0.]))).double()
    m=len(z);groups=(tuple(range(m)),tuple(range(m,2*m)));z=z+z
    energies={};electronic={};e=R.new_zeros(());f=torch.zeros_like(R)
    for i,g in enumerate(groups):
        a,b,P=calculate([z[k] for k in g],R[list(g)])
        x=torch.zeros_like(R);x[list(g)]=b
        energies[i,]=(a,x);electronic[i,]={"density":P};e+=a;f+=x
    c=AdaptiveComplex.build(2)
    x=electronic_features(z,R,groups,c,(e,f,energies),electronic)
    full,force,_=calculate(z,R)
    return x,{"energy":float((full-e).abs()),"forces":float((force-f).norm())}

def run(out):
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1)
    train=[];cal=[];held=[];t=time.perf_counter()
    for family in ("H2","He","LiH"):
        for split,distances in (("train",(3.5,4.,5.,6.,7.,8.)),("cal",(3.8,4.5,5.5,6.5,7.5)),("seen_test",(4.25,6.25,7.75))):
            for d in distances:
                x,y=sample(family,d,.35)
                g=(family,d)
                if split=="train":train.append((g,x,y))
                elif split=="cal":cal.append((g,x,y))
                else:held.append((split,g,x,y))
    for family in ("HF","water"):
        for d in (4.,5.5,7.):
            x,y=sample(family,d,.35);held.append(("family_holdout",(family,d),x,y))
    model=LogRidge.fit(train);calibration=model.calibrate(cal,alpha=.2)
    rows=[]
    for split,g,x,y in held:
        strict=model.predict(x);ood=any(not np.isfinite(v) for v in strict.values())
        prediction=model.predict(x,strict=False);upper=calibration.inflate(prediction)
        rows.append(dict(split=split,group=g,actual=y,diagnostic_extrapolation=prediction,upper_diagnostic=upper,
            within_calibrated_feature_box=not ood,eligible_for_audit=not ood,
            covers_all=all(y[k]<=upper[k] for k in y),accepted=False if ood else all(upper[k]<=v for k,v in {"energy":.01,"forces":.02}.items())))
    torch.save(dict(model=vars(model),calibration=vars(calibration)),out/"chemical-transfer.pt")
    return dict(method="independent PySCF RHF/STO-3G",training_groups=len(train),calibration_groups=len(cal),rows=rows,
          training_families=["H2","He","LiH"],unseen_families=["HF","water"],margins=calibration.margins,elapsed_seconds=time.perf_counter()-t,
          scope="deterministic small dimers; no cross-family coverage guarantee; OOD rejection is feature-range heuristic")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    r=run(a.output);s=json.dumps(r,indent=2,allow_nan=False);print(s);(a.output/"chemical-transfer.json").write_text(s+"\n")
