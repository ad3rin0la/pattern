"""Time hierarchical energy and force on dilute finite molecular charts."""
import argparse,json,math,time
from pathlib import Path
from perc_cpu import isolate
isolate()
import torch
from tope.quantum.perc.hierarchical_observables import HierarchicalObservablePERC
from tope.quantum.perc.observable_potential import CHANNELS
from tope.quantum.perc.global_complex import GlobalComplex

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.manual_seed(0);torch.set_num_threads(1)
    m=HierarchicalObservablePERC(6,{k:(6,2) for k in CHANNELS},("x",)).double()
    rows=[]
    for n in (16,64,256):
        R=torch.zeros(n,3,dtype=torch.double);R[:,0]=torch.arange(n)*2.5
        z=torch.ones(n,dtype=torch.long);groups=[[i] for i in range(n)]
        hierarchy=GlobalComplex.from_geometry(R,leaf_size=8)
        t=time.perf_counter();e,f,d=m.energy_forces(z,R,groups,context="x",hierarchy=hierarchy)
        row=dict(atoms=n,seconds=time.perf_counter()-t,six_body_cells=math.comb(n,6),finite=bool(torch.isfinite(e) and torch.isfinite(f).all()),net_force=float(f.sum(0).norm()))
        rows.append(row);print(json.dumps(row),flush=True)
        a.output.write_text(json.dumps(rows,indent=2))
        if not row["finite"]:raise RuntimeError("nonfinite scaling result")
if __name__=="__main__":main()
