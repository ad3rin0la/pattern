"""Small native RHF fragment-order calibration experiment.

H2 trimers in five distinct orientation/shape families. Train/calibrate/test
on disjoint entire families. This is not a protein or correlated reference
benchmark; STO-3G RHF omits dispersion correlation and has BSSE.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from perc_cpu import isolate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--openmp",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--frames",type=int,default=5)
    p.add_argument("--epochs",type=int,default=120)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path)
    args=p.parse_args()
    if min(args.frames,args.epochs,args.threads)<1:p.error("positive controls required")
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    if args.isolated:isolate()
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    from tope.quantum.perc.native.gaussian import build
    from tope.quantum.perc.compression.manybody_reference import fragment_expansion,native_rhf_subset
    from tope.quantum.perc.compression.learned_resolution import (
        ResolutionCCANN,ResolutionRecord,normalized_errors,score_loss,empirical_margin,
        evaluate_records,adaptive_prediction,
    )
    from itertools import combinations
    DT=torch.float64
    # Illustrative tolerances, deliberately explicit in atomic units.
    et,ft=1e-4,1e-3
    fragments=((0,1),(2,3),(4,5))
    # Each cell is the union of complete molecular fragments.
    cells=tuple(tuple(i for j in group for i in fragments[j])
                for k in (1,2,3) for group in combinations(range(3),k))
    z=torch.ones(6,dtype=torch.long)
    records=[];raw=[];groups=("parallel_triangle","crossed_triangle","tilted_chain","skew_triangle","mixed_chain")
    train_groups=groups[:3];cal_groups=groups[3:4];test_groups=groups[4:]
    t0=time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        library=build(output=Path(tmp)/"gaussian.so",openmp=args.openmp)
        solve=native_rhf_subset(backend="cpp",native_library=library)
        for k,group in enumerate(groups):
            for f in range(args.frames):
                d=2.8+3.2*f/max(1,args.frames-1)
                if k in (2,4):
                    centers=torch.tensor([[0.,0.,0.],[d,0.,0.],[2*d,.2*d,0.]],dtype=DT)
                else:
                    centers=torch.tensor([[0.,0.,0.],[d,0.,0.],[.5*d,.866*d,0.]],dtype=DT)
                vectors=[
                    [(0,0,1),(0,0,1),(0,0,1)],
                    [(0,0,1),(1,0,0),(0,1,0)],
                    [(0,0,1),(.4,0,1),(0,.6,1)],
                    [(0,0,1),(.6,.4,1),(-.6,1,0)],
                    [(.2,0,1),(0,1,1),(1,.2,1)]
                ][k]
                axis=torch.tensor(vectors,dtype=DT);axis=axis/axis.norm(dim=1,keepdim=True)
                r=torch.stack((centers-.7*axis,centers+.7*axis),dim=1).reshape(6,3)
                data=fragment_expansion(z,r,fragments,solve)
                # Pair candidate includes all monomers/dimers; full candidate
                # is a direct six-AO solve. Proxy uses n_AO^4, not timing.
                cost=torch.tensor([3*2**4+3*4**4,6**4],dtype=DT)
                record=ResolutionRecord(z,r,cells,data.energies[1:],data.forces[1:],group,
                         "native PERC RHF/STO-3G frozen neutral H2 fragments; no counterpoise",cost)
                records.append(record)
                raw.append({"group":group,"separation_bohr":d,"positions_bohr":r.tolist(),
                     "energies_hartree":data.energies.tolist(),"forces_hartree_per_bohr":data.forces.tolist(),
                     "three_body_energy_hartree":float(data.coefficients[(0,1,2)]),
                     "three_body_force_norm":float(data.force_coefficients[(0,1,2)].norm())})
    elapsed=time.perf_counter()-t0
    train=[r for r in records if r.group in train_groups]
    cal=[r for r in records if r.group in cal_groups]
    test=[r for r in records if r.group in test_groups]
    model=ResolutionCCANN(1,width=16).double()
    opt=torch.optim.Adam(model.parameters(),lr=.005)
    for _ in range(args.epochs):
        opt.zero_grad()
        loss=torch.stack([score_loss(model,r,et,ft) for r in train]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
    model.eval()
    margin=empirical_margin(model,cal,energy_tol=et,force_tol=ft,training_groups=train_groups)
    def summarize(data):
        rows=evaluate_records(model,data,margin,energy_tol=et,force_tol=ft)
        return {"count":len(rows),"pass_count":sum(r["passed"] for r in rows),
                "score_covered_count":sum(r["score_covered"] for r in rows),
                "pair_only_count":sum(r["weights"][-1]==0 for r in rows),
                "full_only_count":sum(r["weights"][0]==0 for r in rows),
                "pair_reference_pass_count":sum(bool((x.energies[0]-x.energies[-1]).abs()<=et and (x.forces[0]-x.forces[-1]).norm()<=ft) for x in data),
                "max_energy_error":max(r["energy_error"] for r in rows),
                "max_force_error":max(r["force_error"] for r in rows),
                "active_cost_over_full":sum(r["active_cost_proxy"] for r in rows)/sum(r["reference_cost_proxy"] for r in rows),
                "rows":rows}
    result={"method":"native PERC RHF/STO-3G","seed":args.seed,"epochs":args.epochs,
            "reference_generation_seconds":elapsed,"energy_tol_hartree":et,
            "force_tol_hartree_per_bohr":ft,"training_groups":train_groups,
            "calibration_groups":cal_groups,"test_groups":test_groups,
            "margin_log1p_error":margin.tolist(),"training_final_loss":float(loss.detach()),
            "train":summarize(train),"calibration":summarize(cal),"test":summarize(test),
            "reference_data":raw}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2))
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"state_dict":model.state_dict(),"margin":margin,"width":16,"levels":1,
                    "length_scale_bohr":4.,"energy_tol":et,"force_tol":ft,
                    "train_groups":train_groups,"calibration_groups":cal_groups,"seed":args.seed},args.checkpoint)
    print(json.dumps({k:v for k,v in result.items() if k!="reference_data"},indent=2))
    # Poor held-out calibration is a scientific result, not a CI failure.
    # Numerical non-finiteness, SCF failure or invalid labels raise above.
    return 0


if __name__=="__main__":raise SystemExit(main())
