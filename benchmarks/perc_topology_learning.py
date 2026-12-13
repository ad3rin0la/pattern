"""Train actual native RHF fragment-omission and joint policy controls.

Distinct geometries for train/calibration/test; small deterministic systems,
not a transferable production error model. All expensive labels offline.
"""
import argparse,json,time,statistics
from pathlib import Path
import torch
from perc_cpu import isolate
isolate()
from tope.quantum.perc import PERCSolver,AdaptiveComplex,FragmentChart,Representation
from tope.quantum.perc.topology_learning import (LogRidge,electronic_features,
    representation_features,calibrated_tail_provider)

def geometry(n,d):
    return torch.tensor([[0.,0.,i*d+j*.74] for i in range(n) for j in (0,1)],dtype=torch.double)

def run(out,repeat=2):
    if repeat<1:raise ValueError("positive repeats required")
    torch.set_num_threads(1);solver=PERCSolver();train=[];cal=[];test=[];policy_rows=[];policy_test=[]
    t0=time.perf_counter()
    # Interleaved geometries with disjoint group IDs; hold out sizes for scaling,
    # not for claiming coverage beyond the model's training support.
    for n in (2,3):
        z=[1]*(2*n);groups=tuple((2*i,2*i+1) for i in range(n))
        for split,ds in (("train",[4.,5.,6.,7.,8.,9.]),("cal",[4.4,5.4,6.4,7.4,8.4,8.8]),("test",[4.7,6.7,8.7])):
            for d in ds:
                R=geometry(n,d);g=(n,d);ref=solver.solve_fixed(z,R,forces=False)
                for order in (1,2):
                    if order==2 and n==2:
                        # Full order control is allowed for offline labels, not reference-free deployment.
                        cells=[(0,1)]
                    else:cells=[(i,i+1) for i in range(n-1)] if order==2 else []
                    c=AdaptiveComplex.build(n,cells);electronic={}
                    start=time.perf_counter()
                    state=FragmentChart(groups,c).evaluate(solver,z,R,forces=False,electronic_state=electronic)
                    seconds=time.perf_counter()-start
                    err=abs(float(state[0]-ref.energy))
                    if order==1:
                        x=electronic_features(z,R,groups,c,state,electronic)
                        {"train":train,"cal":cal,"test":test}[split].append((g,x,{"energy":err}))
                    rep=Representation(c,order,1,0,"float64","rhf")
                    ctx=[n,d]
                    row=(g,representation_features(rep,ctx),{"energy":err,"cost":seconds})
                    if split=="train":policy_rows.append(row)
                    if split=="test":policy_test.append((g,rep,ctx,row[2]))
    model=LogRidge.fit(train);calibration=model.calibrate(cal,alpha=.2)
    policy=LogRidge.fit(policy_rows)
    accuracy=[]
    for g,x,y in test:
        p=model.predict(x,strict=False);upper=calibration.inflate(p)
        accuracy.append(dict(group=g,actual=y,predicted=p,upper=upper,covered=y["energy"]<=upper["energy"]))
    # Evaluate predicted joint ranking against measured labels on held-out
    # candidate sets. Rank, precision and fidelity are constant in this
    # control and are NOT represented as learned distinctions.
    choices=[]
    for g in sorted(set(row[0] for row in policy_test)):
        rows=[r for r in policy_test if r[0]==g]
        rep,_,_=solver.optimize_representation([r[1] for r in rows],
            lambda r:(None,next(v[3]["cost"] for v in rows if v[1]==r),{"energy":next(v[3]["energy"] for v in rows if v[1]==r)}),
            {"energy":.01},learned_model=policy,context=rows[0][2],max_evaluations=len(rows))
        choices.append(dict(group=g,selected_order=rep.order))
    torch.save(dict(omission=vars(model),policy=vars(policy),calibration=vars(calibration)),out/"topology_models.pt")
    scaling=[]
    for n in (2,3,4):
        R=geometry(n,7.);z=[1]*(2*n);groups=tuple((2*i,2*i+1) for i in range(n))
        c=AdaptiveComplex.build(n)
        def fixed():return solver.solve_fixed(z,R,forces=False)
        def adaptive():return FragmentChart(groups,c).evaluate(solver,z,R,forces=False)[0]
        fixed();adaptive();t=[];u=[]
        for j in range(repeat):
            start=time.perf_counter();e=fixed().energy;t.append(time.perf_counter()-start)
            start=time.perf_counter();a=adaptive();u.append(time.perf_counter()-start)
        error=abs(float(e-a));scaling.append(dict(atoms=2*n,fragments=n,fixed_seconds=statistics.median(t),fragment_seconds=statistics.median(u),energy_error_eV=error,
              speedup=statistics.median(t)/statistics.median(u) if error<=.01 else None,
              scope="fixed singleton chart timing; no learned planning overhead"))
    return dict(training_rows=len(train),calibration_rows=len(cal),test_rows=len(test),policy_training_rows=len(policy_rows),held_out=accuracy,policy_choices=choices,scaling=scaling,elapsed_seconds=time.perf_counter()-t0,
        scope="small H2 controls; no cross-chemistry generalization or GPU performance claim")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--repeat",type=int,default=2);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    r=run(a.output,a.repeat);s=json.dumps(r,indent=2,allow_nan=False);print(s);(a.output/"topology-learning.json").write_text(s+"\n")
