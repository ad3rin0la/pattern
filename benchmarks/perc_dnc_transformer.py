"""CPU routing benchmark on correlated Hubbard dimer and four-site chain.
Times include attention, audit, memory commit when enabled, not ground-state solve.
No uniform rank, force or molecular transfer claims.
"""
import json
from time import perf_counter
import numpy as np
try:
    from tope.quantum.perc.correlation_field import ChargeMPO,solve_correlation_field
    from tope.quantum.perc.block_response import density_sources,transfer_sources
    from tope.quantum.perc.dnc_transformer import DNCTransformer,GeneratorMemory
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from correlation_field import ChargeMPO,solve_correlation_field
    from block_response import density_sources,transfer_sources
    from dnc_transformer import DNCTransformer,GeneratorMemory


def run():
    rows=[]
    for n in (2,4):
        h=ChargeMPO.hubbard(n)
        g=solve_correlation_field(h,[1,2]*(n//2),max_rank=16,sweeps=3).state
        src=density_sources(n)+transfer_sources(n,[(i,i+1) for i in range(n-1) if i%2==0])
        engine=DNCTransformer(memory=GeneratorMemory(capacity=48),top_k=40)
        options=dict(max_rank=16,max_basis=32,tolerance=1e-8,max_elements=15_000_000)
        def solve(label,**kw):
            start=perf_counter();r=engine.solve(h,g,src,frame=("Hubbard",n),**options,**kw)
            dt=perf_counter()-start
            row={"sites":n,"sources":len(src),"mode":label,"seconds":dt,
                 "accepted":r.diagnostics["accepted"],"attempts":r.diagnostics["attempts"],
                 "memory":r.diagnostics["memory"]}
            return r,row
        cold,rc=solve("cold")
        warm,rw=solve("warm",write=False)
        rw["susceptibility_difference"]=float(np.linalg.norm(warm.response.susceptibility-
                                                              cold.response.susceptibility,2))
        assert rc["accepted"] and rw["accepted"] and rw["susceptibility_difference"]<1e-7
        rows.extend((rc,rw))
    return rows


if __name__=="__main__":print(json.dumps(run(),indent=2))
