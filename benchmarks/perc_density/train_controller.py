"""Train/evaluate bounded PERC refinement on molecular CASCI references.

Requires PySCF. Small active spaces cap the only dense reference array.
Run from repository root: python benchmarks/perc_density/train_controller.py
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time
from types import ModuleType
import numpy as np
import torch
from pyscf import gto, scf, mcscf, fci, lib

# Load core research modules without optional graph packages.
root=Path(__file__).resolve().parents[2]/"tope"/"quantum"
for name,path in [("_training_q",root),("_training_q.perc",root/"perc"),
                  ("_training_q.perc.compression",root/"perc"/"compression")]:
    package=ModuleType(name);package.__path__=[str(path)];sys.modules[name]=package
from _training_q.perc.density_field import DensityField,OperatorDNC
from _training_q.perc.density_control import LearnedRefinement, BoundAwareRefinement
from _training_q.perc.electron_nuclear import TensorTrain, norm, scale
from _training_q.perc.electronic_density import electronic_density


def chain(n,spacing):
    return [("H",(0.,0.,i*spacing)) for i in range(n)]


def molecules():
    # Angstrom. Whole molecules are distinct between train and holdout.
    return [
        ("H4-0.8","train",chain(4,.8),4),
        ("H4-1.5","train",chain(4,1.5),4),
        ("H6-1.0","train",chain(6,1.),4),
        ("H8-1.2","train",chain(8,1.2),4),
        ("water","train",[("O",(0.,0.,0.)),("H",(.758,0.,.587)),("H",(-.758,0.,.587))],4),
        ("H6-1.4","holdout",chain(6,1.4),6),
        ("H10-1.1","holdout",chain(10,1.1),4),
        ("H12-1.3","holdout",chain(12,1.3),4),
        ("ammonia","holdout",[("N",(0.,0.,.1)),*[
            ("H",(.94*math.cos(t),.94*math.sin(t),-.27)) for t in (0,2*math.pi/3,4*math.pi/3)]],4),
        ("methane","holdout",[("C",(0.,0.,0.)),*[
            ("H",(.629*x,.629*y,.629*z)) for x,y,z in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))]],4),
    ]


def cas_state(atoms,ncas,max_bond=8):
    mol=gto.M(atom=atoms,basis="sto-3g",unit="Angstrom",verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-10)
    if not mf.converged:raise RuntimeError("RHF did not converge")
    cas=mcscf.CASCI(mf,ncas,ncas)
    energy,_,ci,_,_=cas.kernel()
    if not cas.fcisolver.converged:raise RuntimeError("CASCI did not converge")
    strings=fci.cistring.make_strings(range(ncas),ncas//2)
    ref=torch.zeros(2**(2*ncas),dtype=torch.double)
    for i,a in enumerate(strings):
        ai=[q for q in range(ncas) if int(a)&(1<<q)]
        for j,b in enumerate(strings):
            bi=[q for q in range(ncas) if int(b)&(1<<q)]
            # Alpha-then-beta determinants -> interleaved Fock basis.
            sign=(-1)**sum(q<p for p in ai for q in bi)
            bits=[int(q in ai) if s==0 else int(q in bi)
                  for q in range(ncas) for s in range(2)]
            index=sum(v<<(len(bits)-1-k) for k,v in enumerate(bits))
            ref[index]=sign*float(ci[i,j])
    # Charge-block TT-SVD: numerical singular-value degeneracies must not
    # mix alpha/beta number sectors when a bond cap truncates the basis.
    a=ref.reshape(1,-1)
    charges=[(0,0)]
    cores=[]
    for site in range(2*ncas-1):
        matrix=a.reshape(a.shape[0]*2,-1)
        rows={}
        for i,(na,nb) in enumerate(charges):
            for occ in (0,1):
                charge=(na+occ*(site%2==0),nb+occ*(site%2==1))
                rows.setdefault(charge,[]).append(2*i+occ)
        cols={}
        remaining=2*ncas-site-1
        for index in range(2**remaining):
            bits=[(index>>(remaining-1-k))&1 for k in range(remaining)]
            na=sum(v for k,v in enumerate(bits,site+1) if k%2==0)
            nb=sum(v for k,v in enumerate(bits,site+1) if k%2==1)
            cols.setdefault((ncas//2-na,ncas//2-nb),[]).append(index)
        candidates=[]
        for charge,ri in rows.items():
            ci_idx=cols.get(charge,[])
            if not ci_idx:continue
            block=matrix[ri][:,ci_idx]
            u,sv,vh=torch.linalg.svd(block,full_matrices=False)
            for j,v in enumerate(sv):
                if float(v)>1e-12:
                    candidates.append((float(v),charge,ri,ci_idx,u[:,j],v*vh[j]))
        selected=sorted(candidates,key=lambda t:-t[0])[:max_bond]
        if not selected:raise RuntimeError("empty charge TT")
        left=matrix.new_zeros(matrix.shape[0],len(selected))
        right=matrix.new_zeros(len(selected),matrix.shape[1])
        for j,(_,_,ri,ci_idx,u,v) in enumerate(selected):
            left[ri,j]=u
            right[j,ci_idx]=v
        cores.append(left.reshape(a.shape[0],2,len(selected)))
        a=right
        charges=[t[1] for t in selected]
    cores.append(a.reshape(a.shape[0],2,1))
    state=TensorTrain(tuple(cores))
    # Orthonormal TT-SVD truncation gives norm of missing component.
    discarded=math.sqrt(max(0.,float(ref.norm())**2-norm(state)**2))
    state=scale(state,1/norm(state))
    # Audit spin-summed one-particle density against independent PySCF CI.
    d=electronic_density(state,range(2*ncas)).gamma
    expected=torch.as_tensor(fci.direct_spin1.make_rdm1(ci,ncas,(ncas//2,ncas//2)))
    error=float((d[::2,::2]+d[1::2,1::2]-expected).norm())
    if error>8*ncas*discarded+1e-6:raise RuntimeError("CI/TT convention mismatch")
    return state,dict(atoms=len(atoms),total_electrons=mol.nelectron,active_orbitals=ncas,
                      active_electrons=ncas,casci_energy_hartree=float(energy),
                      state_discarded_norm=discarded,rdm_error=error)


def sample_state(state,n,policy=None,budget=5):
    field=DensityField(range(2*n),n,spin=(1,-1)*n,spin_target=0,
          memory=OperatorDNC(max_channels=3,max_bond=8,tolerance=2e-3,
                             symmetry_tolerance=1e-5),
          controller=policy,refinement_budget=budget)
    start=time.perf_counter()
    sample=field.sample(state,refine=True)
    return dict(root_error=sample.root_error_bound,accepted=sample.accepted,
                refinements=sample.refinement_count,cell_residual_sum=sum(x.residual for x in sample.fits),
                stored_parameters=sum(o.parameters for b in field.memory.bases.values() for o in b),seconds=time.perf_counter()-start)


def run(output,steps=200,local_utility=False):
    lib.num_threads(1);torch.set_num_threads(1);torch.manual_seed(81)
    policy_class=LearnedRefinement if local_utility else BoundAwareRefinement
    policy=policy_class(hidden=24,replay_capacity=512)
    data=[]
    for name,split,atoms,n in molecules():
        state,meta=cas_state(atoms,n)
        data.append((name,split,n,state,meta))
        if split=="train":
            # Collect measured utility for all independent cells.
            sample_state(state,n,policy,budget=None)
        print("reference",name,meta,flush=True)
    optimizer=torch.optim.Adam(policy.parameters(),lr=.005)
    losses=[policy.train_rank_step(optimizer) for _ in range(steps)]
    # Freeze the learned controller and do not retain evaluation labels.
    trained=policy_class(hidden=24,replay_capacity=1)
    trained.load_state_dict(policy.state_dict())
    trained.eval()
    trained.observe=lambda *args,**kwargs: None
    physics=BoundAwareRefinement(hidden=24,replay_capacity=1)
    physics.observe=lambda *args,**kwargs: None
    rows=[]
    for name,split,n,state,meta in data:
        row=dict(name=name,split=split,**meta,
                 residual_policy=sample_state(state,n,budget=10),
                 learned_policy=sample_state(state,n,trained,budget=10),
                 bound_policy=sample_state(state,n,physics,budget=10))
        rows.append(row);print("evaluation",row,flush=True)
    holdout=[r for r in rows if r["split"]=="holdout"]
    result=dict(seed=81,objective="local utility" if local_utility else "global bound aware",reference="STO-3G RHF + CASCI, capped TT conversion",
                steps=steps,replay=len(policy.replay),initial_loss=losses[0],final_loss=losses[-1],
                rows=rows,holdout_mean_root_error={
                    k:float(np.mean([r[k]["root_error"] for r in holdout]))
                    for k in ("residual_policy","bound_policy","learned_policy")},
                weights={name:t.detach().cpu().tolist() for name,t in policy.state_dict().items()})
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print("summary",result["holdout_mean_root_error"],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("controller_results.json"))
    parser.add_argument("--steps",type=int,default=200)
    parser.add_argument("--local-utility",action="store_true")
    args=parser.parse_args()
    run(args.output,args.steps,args.local_utility)
