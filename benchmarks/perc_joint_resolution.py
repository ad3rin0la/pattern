"""Native joint-resolution experiment; report negative results, not just pass rate."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from itertools import combinations

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from perc_cpu import isolate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--openmp",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--frames",type=int,default=4)
    p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--fine-epochs",type=int,default=15)
    p.add_argument("--ensemble",type=int,default=2)
    p.add_argument("--extended-forces",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path)
    args=p.parse_args()
    if min(args.threads,args.frames,args.epochs,args.ensemble)<1 or args.fine_epochs<0:p.error("invalid controls")
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    if args.isolated:isolate()
    import torch
    torch.set_num_threads(args.threads)
    from tope.quantum.perc.native.gaussian import build
    from tope.quantum.perc.compression import (
        native_rhf_subset,fragment_expansion,ResolutionRecord,JointRecord,JointResolutionCCANN,
        supervised_loss,joint_loss,calibrate_ensemble,evaluate_joint,local_jet_prediction,
        compressed_rank_reference,precision_audit,native_correlated,correlated_subset,native_fragment_energy,
    )
    from tope.quantum.perc.compression.joint_resolution import targets
    D=torch.float64;et,ft=1e-4,1e-3
    def tensor(v):return torch.tensor(v,dtype=D)
    fragments=((0,1),(2,3),(4,5))
    sets=tuple(g for k in (1,2,3) for g in combinations(range(3),k))
    cells=tuple(tuple(i for k in g for i in fragments[k]) for g in sets)
    groups=tuple(f"geometry-{i}" for i in range(8))
    splits={"train":groups[:4],"calibration":groups[4:6],"test":groups[6:]}
    records=[];correlated=[];extra=[];failures=[];raw=[];start=time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        lib=build(output=Path(tmp)/"gaussian.so",openmp=args.openmp)
        kw=dict(backend="cpp",native_library=lib)
        solve=native_rhf_subset(**kw)
        for k,group in enumerate(groups):
            for i in range(args.frames):
                d=2.9+3.6*i/max(1,args.frames-1)
                # Fixed whole geometry families, not random frame splits.
                if k%2:
                    centers=tensor([[0,0,0],[d,0,0],[2*d,.12*k*d,0]])
                else:
                    centers=tensor([[0,0,0],[d,0,0],[.5*d,(.7+.035*k)*d,0]])
                axis=tensor([[.07*k,0,1],[.2+.12*k,math.sin(k+.1),1],
                             [math.cos(k+.3),.1*k,1]])
                axis=axis/axis.norm(dim=1,keepdim=True)
                r=torch.stack((centers-.7*axis,centers+.7*axis),dim=1).reshape(6,3)
                z=torch.ones(6,dtype=torch.long)
                mb=fragment_expansion(z,r,fragments,solve)
                # Low-rank chart and precision are separately evaluated
                # reference-point candidates; no production rank switching
                # or differentiable FP32 rounding is implied.
                rank=12
                try:
                    e,f,piv=compressed_rank_reference(z,r,rank,native_library=lib)
                    pa=precision_audit(z,r,native_library=lib)
                except (ValueError,RuntimeError) as exc:
                    failures.append(dict(group=group,separation=d,stage="joint candidates",error=str(exc)))
                    continue
                rank=len(piv)
                energies=torch.stack((mb.energies[1],e,pa["energy"],mb.energies[2]))
                forces=torch.stack((mb.forces[1],f,pa["forces"],mb.forces[2]))
                # A deliberately explicit algorithmic proxy. Rank costs
                # m*rank versus m*m (packed AO pairs); FP32 discounted by
                # 2 for storage/throughput hypothesis, NOT measured timing.
                m=21;paircost=3*3**2+3*10**2
                costs=tensor([paircost,m*rank,.5*m*m,m*m])
                descriptors=tensor([[2,10,0,64],[3,rank,0,64],[3,m,0,32],[3,m,0,64]])
                record=ResolutionRecord(z,r,cells,energies,forces,group,"native RHF/STO-3G; FP32 approximate force audit",costs)
                s=JointRecord(record,descriptors,torch.stack([mb.coefficients[g] for g in sets]),
                              torch.stack([mb.force_coefficients[g] for g in sets]))
                records.append(s)
                raw.append(dict(group=group,positions=r.tolist(),descriptors=descriptors.tolist(),
                    energies=energies.tolist(),forces=forces.tolist(),costs=costs.tolist(),
                    local_energy=s.local_energy.tolist(),local_force=s.local_force.tolist(),pivots=piv))
        # A separate correlated target; do not pool RHF and DMRG fidelity
        # targets as if they were the same Hamiltonian.
        corrsolve=correlated_subset(step=1e-3,max_spatial=2,**kw)
        for i,d in enumerate((1.1,1.4,1.8,2.2,2.8)):
            z=torch.ones(2,dtype=torch.long);r=tensor([[0,0,0],[0,0,d]])
            try:
                c=native_correlated(z,r,max_spatial=2,**kw)
                e,f=corrsolve(z,r)
                eh,fh=solve(z,r)
                diag=torch.log1p(torch.stack((c.correlation_energy.abs()/et,c.occupation_nonidempotency)))
                rec=ResolutionRecord(z,r,((0,1),),torch.stack((eh,e)),torch.stack((fh,f)),
                    f"bond-{i}","native RHF versus all-orbital DMRG/STO-3G central-difference force",tensor([1,10]))
                correlated.append(JointRecord(rec,tensor([[1,1,0,64],[1,16,0,64]]),correlation=diag))
                extra.append(dict(system=f"H2-{d}",method="DMRG",energy=float(e),
                    rhf_energy=float(eh),correlation_energy=float(c.correlation_energy),
                    occupations=c.natural_occupations.tolist(),forces=f.tolist(),sweep_difference=c.sweep_difference))
            except (ValueError,RuntimeError) as exc:
                failures.append(dict(system=f"H2-{d}",stage="DMRG",error=str(exc)))
        # Complete four-, five-, six-fragment energy expansions; no force
        # label unless the explicit expensive option is enabled.
        def extended(name,z,r,fs,charges=None):
            try:
                opts=dict(**kw,eri_format="cholesky",cholesky_tolerance=1e-9,
                          scf_options={"max_iter":400,"damping":.65})
                e,c=native_fragment_energy(z,r,fs,fragment_charges=charges,**opts)
                row=dict(system=name,atomic_numbers=z,positions=r.tolist(),fragments=fs,
                    fragment_charges=charges,method="native RHF/STO-3G Cholesky 1e-9",
                    orders=e.tolist(),coefficients={str(k):float(v) for k,v in c.items()},
                    subset_count=(1<<len(fs))-1,force_labels=False)
                extra.append(row)
                if args.extended_forces:
                    # Exact dense RHF force path can be expensive, and uses
                    # a distinct ERI representation; store separately.
                    a=fragment_expansion(z,r,fs,solve,fragment_charges=charges)
                    row["dense_orders"]=a.energies.tolist()
                    row["forces"]=a.forces.tolist()
                    row["force_coefficients"]={str(k):v.tolist() for k,v in a.force_coefficients.items()}
                    row["force_labels"]=True
            except (ValueError,RuntimeError) as exc:
                failures.append(dict(system=name,stage="extended reference",error=str(exc)))
        for n in (4,5,6):
            centers=tensor([[5.5*i, .35*(i%2),0.] for i in range(n)])
            r=torch.stack((centers-tensor([0.,0.,.7]),centers+tensor([0.,0.,.7])),dim=1).reshape(2*n,3)
            extended(f"H2-{n}-fragment",[1]*(2*n),r,tuple((2*i,2*i+1) for i in range(n)))
        water=tensor([[0.,0.,0.],[0.,1.4323,1.1072],[0.,-1.4323,1.1072]])
        extended("water-trimer",[8,1,1]*3,torch.cat([water,water+tensor([5.6,0,0]),water+tensor([2.8,4.85,0])]),
                 ((0,1,2),(3,4,5),(6,7,8)))
        extended("LiF-water",[3,9,8,1,1],torch.cat((tensor([[-4.,0.,0.],[4.,0.,0.]]),water+tensor([0.,4.5,0.]))),
                 ((0,),(1,),(2,3,4)),(1,-1,0))
        extended("Li-water-coordination",[3,8,1,1,8,1,1],torch.cat((tensor([[0.,0.,0.]]),water+tensor([4.,0,0]),water+tensor([-4.,0,0]))),
                 ((0,),(1,2,3),(4,5,6)),(1,0,0))
    reference_seconds=time.perf_counter()-start
    parts={k:[s for s in records if s.record.group in v] for k,v in splits.items()}
    if any(not a for a in parts.values()):raise RuntimeError("empty split; inspect reference generation")
    def train_ensemble(data,seed,local_weight=.25):
        models=[];history=[]
        for i in range(args.ensemble):
            torch.manual_seed(seed+i);model=JointResolutionCCANN(width=16).double()
            opt=torch.optim.Adam(model.parameters(),lr=.004)
            # Bootstrap entire train families, not individual frames. Every
            # model sees a different sample of families with replacement.
            gs=sorted({s.record.group for s in data});gen=torch.Generator().manual_seed(seed+i)
            boot=[gs[int(k)] for k in torch.randint(len(gs),(len(gs),),generator=gen)]
            train=[s for g in boot for s in data if s.record.group==g]
            for epoch in range(args.epochs+args.fine_epochs):
                opt.zero_grad()
                terms=[]
                for s in train:
                    l=supervised_loss(model,s,et,ft,local_weight=local_weight)
                    if epoch>=args.epochs:
                        l=.3*l+joint_loss(model,s,et,ft,cost_weight=.15)
                    terms.append(l)
                loss=torch.stack(terms).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            model.eval();models.append(model)
            history.append(dict(seed=seed+i,bootstrap_groups=boot,final_loss=float(loss.detach())))
        return models,history
    models,history=train_ensemble(parts["train"],43)
    margin=calibrate_ensemble(models,parts["calibration"],et,ft,training_groups=splits["train"])
    confidence=calibrate_ensemble(models,parts["calibration"],et,ft,training_groups=splits["train"],alpha=.1)
    def summary(part):
        a=evaluate_joint(models,part,margin,et,ft)
        local=[]
        for s in part:
            e,f,w=local_jet_prediction(models[0],s,list(range(6)))
            local.append(dict(passed=bool((e-s.record.energies[-1]).abs()<=et and (f-s.record.forces[-1]).norm()<=ft),
                              weights=w.detach().tolist()))
        return dict(count=len(a),pass_count=sum(x["passed"] for x in a),
            covered_count=sum(x["covered"] for x in a),
            max_energy_error=max(x["energy_error"] for x in a),max_force_error=max(x["force_error"] for x in a),
            mean_active_cost_proxy=sum(x["cost"] for x in a)/len(a),
            oracle_cost_proxy=sum(float(s.record.costs[torch.cat(((targets(s,et,ft)<=math.log(2)).all(-1),torch.tensor([True])))] .min()/s.record.costs[-1]) for s in part)/len(part),
            local_pass_count=sum(x["passed"] for x in local),
            active_counts=[sum(x["weights"][i]!=0 for x in a) for i in range(4)],
            rows=a,local_rows=local)
    result=dict(method="native PERC",energy_tol=et,force_tol=ft,reference_seconds=reference_seconds,
          candidate_labels=["pair RHF FP64","rank-limited RHF FP64","full RHF FP32 numerical audit","full RHF FP64"],
          cost_proxy="packed-pair products; FP32 0.5 weight assumption; counts all active charts",
          splits=splits,training=history,margin=float(margin),conformal_90pct_finite=bool(torch.isfinite(confidence)),
          summaries={k:summary(v) for k,v in parts.items()},reference_data=raw,extended_references=extra,failures=failures)
    if len(correlated)>=4:
        # Independent correlated-fidelity pilot: only auxiliary correlation
        # labels from DMRG (not direct expensive inference features).
        cm,ch=train_ensemble(correlated[:-2],71,local_weight=0.)
        cgroups=[s.record.group for s in correlated[:-2]]
        cmar=calibrate_ensemble(cm,correlated[-2:-1],et,ft,training_groups=cgroups)
        result["correlated_pilot"]=dict(train_groups=cgroups,training=ch,
            calibration_group=correlated[-2].record.group,test=evaluate_joint(cm,correlated[-1:],cmar,et,ft))
    else:cm=[]
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(state_dicts=[m.state_dict() for m in models],margin=margin,width=16,
                       correlated_state_dicts=[m.state_dict() for m in cm],splits=splits,energy_tol=et,force_tol=ft),args.checkpoint)
    print(json.dumps({k:v for k,v in result.items() if k not in ("reference_data","extended_references")},indent=2))
    print(json.dumps({"extended_summary":[{k:v for k,v in x.items() if k in ("system","method","subset_count","force_labels","orders","correlation_energy")} for x in extra]},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
