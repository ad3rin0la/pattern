"""Held-out native H2 dimer fragment timing, including planning overhead.

Calibration is offline and reported separately. Deterministic geometries
are a numerical control, not a population coverage claim. Independent
full-system RHF is timed only for benchmark comparison, never by the
prospective execution. Energy convention: isolated native STO-3G.
"""
import argparse,json,statistics,time
from pathlib import Path
import torch
from perc_cpu import isolate
isolate()
from tope.quantum.perc import PERCSolver
from tope.quantum.perc.topology_refinement import GroupedOmissionCalibration

def geometry(distance):
    return torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,distance],[0.,0.,distance+.74]],dtype=torch.float64)

def run(repeat=3):
    if repeat<1:raise ValueError("positive repeats required")
    torch.set_num_threads(1);solver=PERCSolver();z=[1]*4;groups=[[0,1],[2,3]]
    def fixed(r):return solver.solve_fixed(z,r,method="rhf",forces=False)
    def isolated(r):return sum(float(solver.solve_fixed([1,1],r[g],method="rhf",forces=False).energy) for g in groups)
    start=time.perf_counter()
    records=[]
    for i,d in enumerate([6.+.4*j for j in range(10)]):
        r=geometry(d);e=float(fixed(r).energy);delta=abs(e-isolated(r))
        records.append((i,{"energy":0.},{"energy":delta}))
    calibration=GroupedOmissionCalibration.fit(records,alpha=.2)
    calibration_seconds=time.perf_counter()-start
    # No fitted electronic predictor in this control; conservative empirical
    # calibration of the zero predictor. All omitted interactions are tail.
    def predict(c,state,electronic):return {},{"energy":0.}
    provider=calibration.provider(predict)
    tol=.01
    rows=[]
    for d in (6.25,7.85,9.45):
        r=geometry(d);ts=[];tf=[];pred=truth=None
        def adaptive():
            return solver.solve(z,r,method="rhf",forces=False,groups=groups,cutoff=2.,
                tolerances={"energy":tol},topology_options={"electronic_bound_provider":provider,"bound_kind":"calibrated"})
        # Warm each path once; time alternating independent calls.
        try:adaptive()
        except RuntimeError as exc:
            rows.append(dict(distance_A=d,status="rejected",reason=str(exc)));continue
        fixed(r)
        for i in range(repeat):
            calls=((adaptive,ts),(lambda:fixed(r),tf)) if i%2==0 else ((lambda:fixed(r),tf),(adaptive,ts))
            for f,times in calls:
                t=time.perf_counter();out=f();times.append(time.perf_counter()-t)
                if times is ts:pred=out
                else:truth=out
        error=abs(float(pred.energy-truth.energy));a=statistics.median(ts);b=statistics.median(tf)
        rows.append(dict(distance_A=d,status="audited",energy_error_eV=error,tolerance_eV=tol,matched_accuracy=error<=tol,
                        adaptive_seconds=a,fixed_seconds=b,speedup_at_matched_accuracy=b/a if error<=tol else None,
                        reference_solves_during_adaptation=pred.diagnostics["reference_solves"],
                        subset_solves=pred.diagnostics["subset_solves"],estimated_tail_eV=pred.diagnostics["bounds"]["energy"]))
    return dict(system="H2 dimer",method="native RHF/STO-3G",calibration_seconds=calibration_seconds,
                calibration_groups=calibration.groups,calibration_margin_eV=calibration.margins["energy"],
                scope="deterministic held-out control; not statistical coverage or enzyme speedup",rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repeat",type=int,default=3);p.add_argument("--output",type=Path);a=p.parse_args()
    data=run(a.repeat);s=json.dumps(data,indent=2,allow_nan=False);print(s)
    if a.output:a.output.write_text(s+"\n")
    raise SystemExit(0 if all(r.get("matched_accuracy",False) for r in data["rows"]) else 1)
