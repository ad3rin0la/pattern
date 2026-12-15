"""End-to-end correlated force sweep comparison and optional profiler trace."""
import argparse
import json
import statistics
import time
from contextlib import nullcontext

import torch
from tope.quantum.perc.execution import Execution
from tope.quantum.perc.gradients import device_tree_forces
from tope.quantum.perc.resident_md import TreeProvider


def benchmark(device, atoms, frames, trace=None):
    if atoms not in (2,4) or frames<3:
        raise ValueError("H2/H4 and at least three frames required")
    results = {}
    reference = []
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device=="cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    modes = ("eager","graph","graph_deferred","resident_graph_deferred") if device=="cuda" else ("eager","resident")
    for mode in modes:
        run=Execution(device,cuda_graphs="graph" in mode,
                      deferred_audit="deferred" in mode,profile_sweeps=bool(trace))
        provider=TreeProvider([1]*atoms,run) if "resident" in mode else None
        r=run.tensor(torch.tensor([[0.,0.,1.5*i] for i in range(atoms)],dtype=torch.double))
        times,errors,force_errors=[],[],[]
        previous=None
        # Warm backend, not the graph or resident chart under measurement.
        device_tree_forces([1]*atoms,r,Execution(device))
        run.synchronize()
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats(run.device)
        def evaluate(j):
            nonlocal previous
            x=r.clone()
            x[-1,2]+=.001*j
            if provider is None:
                return device_tree_forces([1]*atoms,x,run)
            e,f,previous=provider(x,previous)
            return e,f
        for j in range(frames):
            run.synchronize()
            start=time.perf_counter()
            e,f=evaluate(j)
            run.synchronize()
            times.append(time.perf_counter()-start)
            if mode=="eager":
                reference.append((e.detach().clone(),f.detach().clone()))
            ref_e,ref_f=reference[j]
            errors.append(float((e-ref_e).abs()))
            force_errors.append(float((f-ref_f).abs().max()))
        row=dict(first_frame_seconds=times[0],steady_median_seconds=statistics.median(times[1:]),
                 total_seconds=sum(times),samples=times,max_energy_error_Ha=max(errors),
                 max_force_error_Ha_bohr=max(force_errors),captures=run.graph.captures,
                 replays=run.graph.replays,failed_graph_signatures=len(run.graph.failed))
        if device=="cuda":
            row["peak_allocated_bytes"]=torch.cuda.max_memory_allocated(run.device)
        # Profile separately, so instrumentation does not contaminate timings.
        if trace:
            with torch.profiler.profile(activities=activities,record_shapes=True) as prof:
                evaluate(frames)
                run.synchronize()
            prof.export_chrome_trace(trace+"-"+mode+".json")
            row["profile"]=[dict(name=e.key,count=e.count,
                cpu_us=e.cpu_time_total,device_us=getattr(e,"device_time_total",0))
                for e in prof.key_averages() if
                any(s in e.key.lower() for s in ("perc::","synchroniz","local_scalar","cudalaunch","cudagraphlaunch","memcpy","linalg_eigh"))]
        results[mode]=row
        run.graph.clear()
    for row in results.values():
        row["steady_speedup"]=results["eager"]["steady_median_seconds"]/row["steady_median_seconds"]
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--atoms",type=int,default=4)
    p.add_argument("--frames",type=int,default=5)
    p.add_argument("--trace",help="Chrome trace file prefix")
    args=p.parse_args()
    print(json.dumps(benchmark(args.device,args.atoms,args.frames,args.trace),indent=2))
