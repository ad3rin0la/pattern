"""Independent molecular fragment many-body reference labels.

Own-subset basis (not counterpoise corrected), closed-shell neutral
fragments, RHF and MP2 analytic gradients. Energies relative to isolated
fragments at same geometry. Full-coordinate force increments via
subset Möbius inversion. Family-disjoint splits.
"""
from itertools import combinations
import argparse,json,time
from pathlib import Path
from perc_cpu import isolate
isolate()
import numpy as np
import torch
from tope.quantum.perc.global_cumulants import mobius_increments
from tope.quantum.perc.general_manybody_tensor import refine_tensor

HA=27.211386245988;B=1.8897261254578281
def geometry(kind,n,spacing):
    # staggered planar ring with different intra-fragment species
    z=[];R=[];groups=[]
    for i in range(n):
        t=2*np.pi*i/n
        center=spacing/(2*np.sin(np.pi/n))*np.array([np.cos(t),np.sin(t),0.])
        if kind=="he":atoms=[2];local=[[0,0,0]]
        elif kind=="h2":atoms=[1,1];local=[[0,0,-.37],[0,0,.37]]
        elif kind=="hf":atoms=[9,1];local=[[0,0,-.46],[0,0,.46]]
        else:raise ValueError("unknown family")
        groups.append(list(range(len(z),len(z)+len(atoms))))
        z.extend(atoms);R.extend((center+np.asarray(local)).tolist())
    return z,np.asarray(R),groups

def compute(z,R,groups,basis,methods):
    from pyscf import gto,scf,mp
    values={m:{():torch.zeros(1+R.size,dtype=torch.double)} for m in methods}
    for k in range(1,len(groups)+1):
        for s in combinations(range(len(groups)),k):
            ids=[i for j in s for i in groups[j]]
            mol=gto.M(atom=[(z[i],tuple(R[i])) for i in ids],basis=basis,unit="Angstrom",verbose=0)
            mf=scf.RHF(mol);mf.conv_tol=1e-11;mf.kernel()
            if not mf.converged:raise RuntimeError("SCF failed: "+str(s))
            for method in methods:
                obj=mf
                if method=="mp2":
                    obj=mp.MP2(mf);obj.kernel()
                g=obj.nuc_grad_method().kernel()
                F=np.zeros_like(R);F[ids]=-g*HA*B
                jet=torch.tensor(np.r_[obj.e_tot*HA,F.ravel()],dtype=torch.double)
                if not torch.isfinite(jet).all():raise RuntimeError("nonfinite reference")
                values[method][s]=jet
    return {m:mobius_increments(v) for m,v in values.items()}

def main():
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--basis",default="6-31g");p.add_argument("--frames",type=int,default=3);p.add_argument("--max-fragments",type=int,default=6)
    p.add_argument("--train-epochs",type=int,default=0);p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if not 3<=a.max_fragments<=6 or a.frames<1:raise ValueError("invalid controls")
    families=[("train","h2",3),("train","h2",4),("train","he",3),("train","he",4),
              ("validation","hf",3),("test","hf",4)]
    if a.max_fragments>=5:families.extend([("train","h2",5),("validation","he",5)])
    if a.max_fragments>=6:families.extend([("train","he",6),("test","h2",6)])
    families=[f for f in families if f[2]<=a.max_fragments]
    rows=[];fail=[];audit=[]
    for split,kind,n in families:
        group=f"{kind}-{n}"
        for frame,d in enumerate(np.linspace(2.6,4.,a.frames)):
            z,R,groups=geometry(kind,n,d);t=time.perf_counter()
            try:
                data=compute(z,R,groups,a.basis,("rhf","mp2"))
                for method,inc in data.items():
                    labels=[dict(sites=list(s),energy=float(v[0]),forces=v[1:].reshape(-1,3).tolist()) for s,v in inc.items() if len(s)>=2]
                    total=sum(v for s,v in inc.items() if len(s)>=2)
                    row=dict(id=f"{group}-{frame}-{method}",group=group,split=split,z=z,positions=R.tolist(),global_groups=groups,
                             charge=0,spin=0,fidelity=method,reference=f"{a.basis} own-subset basis; interaction energy relative to isolated frozen fragments; RHF/MP2",
                             energy=float(total[0]),forces=total[1:].reshape(-1,3).tolist(),fragment_coefficients=labels,
                             energy_by_fragment_order=[sum(float(v[0]) for s,v in inc.items() if len(s)==k) for k in range(2,n+1)])
                    rows.append(row)
                    for k in range(2,n+1):
                        entries={s:v[0] for s,v in inc.items() if len(s)==k}
                        fit,h=refine_tensor(n,k,entries,ranks=(1,2,4),tolerance=1e-5,residual_budget=0)
                        audit.append(dict(id=row["id"],order=k,rank_history=h,energy_error=abs(float(fit.contract())-sum(float(v) for v in entries.values())),l1_bound=fit.coefficient_l1))
                print(json.dumps(dict(group=group,frame=frame,seconds=time.perf_counter()-t)),flush=True)
            except Exception as e:
                fail.append(dict(group=group,frame=frame,error=str(e)))
    a.output.write_text("\n".join(map(json.dumps,rows))+"\n")
    result=dict(records=len(rows),failures=fail,coefficient_count=sum(len(r["fragment_coefficients"]) for r in rows),tensor_audits=audit,
                reference_note="Own-subset basis; BSSE and small basis limit physical accuracy. Fragment order is not atomic order.")
    a.report.write_text(json.dumps(result,indent=2))
    if a.train_epochs:
        from tope.quantum.perc.fragment_learning import train_fragments
        from tope.quantum.perc.multifidelity_potential import MultimodalPERC
        from tope.quantum.perc.pareto_training import train_multimodal
        model,report=train_fragments(rows,epochs=a.train_epochs)
        result["fragment_training"]=report
        if a.checkpoint:torch.save(dict(state_dict=model.state_dict(),model="FragmentManyBody",width=24,max_order=6,report=report),a.checkpoint)
        for order in (0,6):
            torch.manual_seed(0)
            net=MultimodalPERC(width=8,rank=2,order=2,global_order=order,global_rank=3,fidelities=("rhf","mp2"))
            metrics=train_multimodal(net,rows,epochs=a.train_epochs,project=True,target_fidelity="mp2",cost_weight=0.)
            result["core_global" if order else "core_local"]=metrics
            if a.checkpoint:torch.save(dict(state_dict=net.state_dict(),config=dict(width=8,rank=2,order=2,global_order=order,global_rank=3,fidelities=("rhf","mp2")),report=metrics),a.checkpoint.with_name(("global-" if order else "local-")+a.checkpoint.name))
            a.report.write_text(json.dumps(result,indent=2))
    a.report.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="tensor_audits"}))
    if set(r["split"] for r in rows)!={"train","validation","test"}:raise RuntimeError("incomplete splits")
if __name__=="__main__":main()
