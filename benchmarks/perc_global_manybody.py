"""Numerical global higher-order scaling and dense-oracle parity."""
import argparse,json,time,math
from pathlib import Path
from perc_cpu import isolate
isolate()
import torch
from tope.quantum.perc import GlobalComplex,global_channels
from tope.quantum.perc.global_manybody import dense_global_channels

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    rows=[]
    for n in (8,16,64,256,1024):
        R=torch.zeros(n,3,dtype=torch.float64);R[:,0]=torch.arange(n)*2.5
        c=GlobalComplex.from_geometry(R,leaf_size=4)
        v=torch.randn(n,4,dtype=R.dtype)*.1
        t=time.perf_counter();g=global_channels(R,v,c,6,local_order=3);elapsed=time.perf_counter()-t
        row=dict(atoms=n,seconds=elapsed,implicit_six_body=math.comb(n,6),owner_channels=sum(x.numel() for x in g.values()))
        if n<=16:
            t=time.perf_counter();d=dense_global_channels(R,v,c,6,local_order=3)
            row.update(dense_seconds=time.perf_counter()-t,max_error=max(float((g[s]-d[s]).abs().max()) for s in g))
        rows.append(row)
    a.output.write_text(json.dumps(rows,indent=2));print(json.dumps(rows))
if __name__=="__main__":main()
