"""Paired cold/resident molecular force benchmark, in atomic units.

Example: python -m benchmarks.perc_resident --device cuda --atoms 4 --frames 5
Graph mode measures capture overhead as well as steady-state replay.
"""
import argparse
import json
import statistics
import time
import torch

from tope.quantum.perc.execution import Execution
from tope.quantum.perc.gradients import device_tree_forces
from tope.quantum.perc.resident import GraphCache
from tope.quantum.perc.resident_md import TreeProvider


def benchmark(device, atoms=2, frames=5, graph=False):
    if atoms not in (2,4) or frames < 2:
        raise ValueError("use H2/H4 and at least two frames")
    run = Execution(device)
    r = run.tensor(torch.tensor([[0.,0.,1.5*i] for i in range(atoms)],
                                dtype=torch.double))
    coordinates = []
    for j in range(frames):
        x = r.clone()
        x[-1,2] += .001*j
        coordinates.append(x)
    cache = GraphCache(enabled=graph)
    provider = TreeProvider([1]*atoms,run,graph=cache)
    cold, warm, energy_errors, force_errors = [], [], [], []
    previous = None

    def timed(fn):
        run.synchronize()
        start = time.perf_counter()
        value = fn()
        run.synchronize()
        return value, time.perf_counter()-start

    # Warm native library initialization separately from timed chart creation.
    device_tree_forces([1]*atoms,coordinates[0],run)
    run.synchronize()
    if run.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(run.device)
    for x in coordinates:
        (e,f), seconds = timed(lambda: device_tree_forces([1]*atoms,x,run))
        cold.append(seconds)
        (a,b,previous), seconds = timed(lambda: provider(x,previous))
        warm.append(seconds)
        energy_errors.append(float((a-e).abs()))
        force_errors.append(float((b-f).abs().max()))
    result = dict(device=str(run.device), atoms=atoms, frames=frames,
        cold_seconds=cold,resident_seconds=warm,
        end_to_end_speedup=sum(cold)/sum(warm),
        steady_state_speedup=statistics.median(cold[1:])/statistics.median(warm[1:]),
        max_energy_error_Ha=max(energy_errors),
        max_force_error_Ha_bohr=max(force_errors),
        graph_captures=cache.captures,graph_replays=cache.replays)
    if run.device.type == "cuda":
        result["peak_combined_allocated_bytes"] = torch.cuda.max_memory_allocated(run.device)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--atoms",type=int,default=2)
    p.add_argument("--frames",type=int,default=5)
    p.add_argument("--graph",action="store_true")
    args=p.parse_args()
    print(json.dumps(benchmark(args.device,args.atoms,args.frames,args.graph),indent=2))
