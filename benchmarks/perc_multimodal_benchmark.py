"""Controlled general PERC multimodal ablation using independently computed E/F.

RHF and MP2 share a neutral atomic RHF/ROHF subtraction, STO-3G basis.
RHF population cochains are auxiliary labels, not inference inputs.
This is a small molecule pilot, not metal transfer or large-system scaling.
"""
import argparse,json,time,math
from pathlib import Path
from perc_cpu import isolate

def generate(frames):
    import numpy as np
    import torch
    from pyscf import gto,scf,mp,lib
    from tope.quantum.perc.electronic_cochains import electronic_cochains
    lib.num_threads(1)
    B=1.8897261254578281;HA=27.211386245988
    systems=[
        ("train","h2",[1,1],[[0,0,0],[0,0,.74]]),
        ("train","hf",[9,1],[[0,0,0],[0,0,.92]]),
        ("train","water",[8,1,1],[[0,0,0],[.76,0,.59],[-.76,0,.59]]),
        ("train","ammonia",[7,1,1,1],[[0,0,0],[.94,0,.38],[-.47,.814,.38],[-.47,-.814,.38]]),
        ("train","methane",[6,1,1,1,1],[[0,0,0],[.63,.63,.63],[-.63,-.63,.63],[.63,-.63,-.63],[-.63,.63,-.63]]),
        ("validation","co",[6,8],[[0,0,0],[0,0,1.13]]),
        ("validation","n2",[7,7],[[0,0,0],[0,0,1.10]]),
        ("test","hcn",[1,6,7],[[0,0,0],[0,0,1.07],[0,0,2.23]]),
        ("test","co2",[6,8,8],[[0,0,0],[0,0,1.16],[0,0,-1.16]])]
    spins={1:1,6:2,7:3,8:2,9:1};refs={}
    for z,s in spins.items():
        m=gto.M(atom=[(z,(0,0,0))],basis="sto-3g",spin=s,verbose=0)
        mf=scf.ROHF(m);mf.conv_tol=1e-10;mf.kernel()
        if not mf.converged:raise RuntimeError("atomic reference failed")
        refs[z]=mf.e_tot
    rows=[];failures=[]
    for split,group,z,xyz in systems:
        for i,scale in enumerate(np.linspace(.86,1.18,frames)):
            R=np.array(xyz)*scale
            try:
                mol=gto.M(atom=[(a,tuple(r)) for a,r in zip(z,R)],basis="sto-3g",unit="Angstrom",verbose=0)
                t=time.perf_counter()
                mf=scf.RHF(mol);mf.conv_tol=1e-11;mf.kernel()
                if not mf.converged:raise RuntimeError("RHF failed")
                g=mf.nuc_grad_method().kernel()
                S=mf.get_ovlp();v,u=np.linalg.eigh(S);X=(u*np.sqrt(v))@u.T
                P=X@mf.make_rdm1()@X
                atoms=[int(a[0]) for a in mol.ao_labels(fmt=False)]
                labels=electronic_cochains(torch.tensor(P),atoms,len(z),spin_density=torch.zeros_like(torch.tensor(P)))
                elapsed=time.perf_counter()-t
                base=dict(group=group,split=split,z=z,positions=R.tolist(),charge=0,spin=0,reference="STO-3G common ROHF atom reference; RHF and MP2")
                ref=sum(refs[a] for a in z)
                row=dict(base,id=f"{group}-{i}-rhf",fidelity="rhf",energy=(mf.e_tot-ref)*HA,forces=(-g*HA*B).tolist(),modalities={k:v.tolist() for k,v in labels.items()},reference_seconds=elapsed)
                t=time.perf_counter()
                pt=mp.MP2(mf);pt.kernel();pg=pt.nuc_grad_method().kernel()
                corr=pt.make_rdm1(ao_repr=True)-mf.make_rdm1()
                c=electronic_cochains(torch.tensor(P),atoms,len(z),correlation_density=torch.tensor(X@corr@X))
                high=dict(base,id=f"{group}-{i}-mp2",fidelity="mp2",energy=(pt.e_tot-ref)*HA,forces=(-pg*HA*B).tolist(),modalities={**row["modalities"],"correlation":c["correlation"].tolist()},reference_seconds=elapsed+time.perf_counter()-t)
                if not all(math.isfinite(r["energy"]) and np.isfinite(r["forces"]).all() for r in (row,high)):raise RuntimeError("nonfinite label")
                rows.extend((row,high))
            except Exception as exc:failures.append(dict(group=group,frame=i,error=str(exc)))
    return rows,failures

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--write-data",type=Path)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--frames",type=int,default=4)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1])
    p.add_argument("--fidelities",nargs="+",default=["rhf","mp2"])
    a=p.parse_args()
    if a.isolated:isolate()
    import torch
    from tope.quantum.perc.multifidelity_potential import MultimodalPERC
    from tope.quantum.perc.pareto_training import train_multimodal,validate_rows
    torch.set_num_threads(1)
    rows,failures=([json.loads(l) for l in a.data.read_text().splitlines() if l.strip()],[]) if a.data else generate(a.frames)
    if a.write_data:a.write_data.write_text("\n".join(map(json.dumps,rows))+"\n")
    validate_rows(rows)
    configs=[("geometry",False,False,False,False),("geometry_adaptive",False,True,False,False),
             ("multimodal",True,False,False,False),("multimodal_adaptive",True,True,False,False),
             ("multifidelity_multimodal",True,False,True,False),("full",True,True,True,True)]
    report=dict(reference=rows[0]["reference"],count=len(rows),failures=failures,groups=sorted({r["group"] for r in rows}),runs=[],note="same epochs/width/seeds; multifidelity has extra labels and updates; parameter counts differ; timing includes training; rank cost is proxy")
    for name,modal,adaptive,multi,project in configs:
        for seed in a.seeds:
            torch.manual_seed(seed)
            # Equal high-fidelity sample exposure; multi has extra low labels.
            data=rows if multi else [r for r in rows if r["fidelity"]==a.fidelities[-1]]
            model=MultimodalPERC(width=12,rank=3,order=3,fidelities=tuple(a.fidelities),multimodal=modal,adaptive=adaptive,multifidelity=multi)
            t=time.perf_counter()
            result=train_multimodal(model,data,epochs=a.epochs,project=project,target_fidelity=a.fidelities[-1],cost_weight=.001 if adaptive else 0.)
            result.update(model=name,seed=seed,seconds=time.perf_counter()-t,parameters=sum(p.numel() for p in model.parameters()),train_labels=sum(r["split"]=="train" for r in data))
            if a.checkpoint_dir:
                a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
                torch.save(dict(state_dict=model.state_dict(),config=dict(width=12,rank=3,order=3,fidelities=a.fidelities,multimodal=modal,adaptive=adaptive,multifidelity=multi),report=result),a.checkpoint_dir/f"{name}-{seed}.pt")
            report["runs"].append(result)
            a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
            print(json.dumps(result),flush=True)
    print(json.dumps(dict(count=len(rows),failed=len(failures))))
if __name__=="__main__":main()
