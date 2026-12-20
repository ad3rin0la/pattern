"""Benchmarks: exact separated dimers, small coupled chains, and H2/STO-3G."""
import importlib.util
import json
import math
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import numpy as np

try:
    from tope.quantum.perc.correlation_field import (ChargeMPO,ChargeMPS,
        solve_correlation_field,solve_adaptive_tensor_field,molecular_operator,hubbard_trajectory)
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from correlation_field import (ChargeMPO,ChargeMPS,solve_correlation_field,
        solve_adaptive_tensor_field,molecular_operator,hubbard_trajectory)

fixture=Path(__file__).with_name("test_correlation_field.py")
if not fixture.exists():
    fixture=Path(__file__).resolve().parents[1]/"tests"/"test_perc_correlation_field.py"
spec=importlib.util.spec_from_file_location("field_oracle",fixture)
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)


def run():
    out={"dimers":[],"coupled":[]}
    for n in (2,4,8,16,32,64):
        op=ChargeMPO.hubbard(n,hopping=[float(i%2==0) for i in range(n-1)])
        exact=n/4*(4-np.sqrt(32))
        start=perf_counter()
        result=solve_correlation_field(op,[1,2]*(n//2),max_rank=8,sweeps=2,ground_lower_bound=exact)
        out["dimers"].append({"sites":n,"sector_dimension":str(math.comb(n,n//2)**2),
            "elapsed_s":perf_counter()-start,"exact_energy":float(exact),**asdict(result.certificate)})
    for n in (4,6):
        h,_=oracle.sector_matrix(n,n//2,n//2,list(oracle.hubbard_terms(n,[1.]*(n-1),4.)))
        exact=float(np.linalg.eigvalsh(h)[0])
        result=solve_correlation_field(ChargeMPO.hubbard(n),[1,2]*(n//2),
                              max_rank=64,sweeps=3,ground_lower_bound=exact)
        out["coupled"].append({"sites":n,"sector_dimension":str(math.comb(n,n//2)**2),
                       "exact_energy":exact,**asdict(result.certificate)})
    h,v,c=oracle.hydrogen_integrals()
    ref,_=oracle.sector_matrix(2,1,1,list(oracle.integral_terms(h,v,c)))
    exact=float(np.linalg.eigvalsh(ref)[0])
    op=molecular_operator(h,v,constant=c)
    r,rows=solve_adaptive_tensor_field(op,[1,2],operator_ranks=(1,2,4,8,16),
                           max_rank=4,sweeps=2,ground_lower_bound=exact)
    out["hydrogen"]={"distance_bohr":1.4,"basis":"STO-3G","exact_energy":exact,
                  "initial_operator_rank":op.rank,"operator_candidates":rows,**asdict(r.certificate)}
    trajectory=hubbard_trajectory(ChargeMPS.product([1,2,1,2]),.05,5,max_rank=16)
    out["trajectory"]={"steps":5,"dt":.05,"stokes_residual":trajectory["stokes_residual"],
                         "rejected_trials":trajectory["rejected_trials"],"history":trajectory["history"]}
    return out


if __name__=="__main__":print(json.dumps(run(),indent=2))
