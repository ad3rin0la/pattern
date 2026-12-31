"""Full-size native pair-transfer preflight, or an actual FCIDUMP supplied by user."""
import argparse,json,time
from pathlib import Path
import torch
from .weighted_complementary import weighted_tree,GroupedWigner,build_weighted
from .direct_integrals import IntegralColumns
from .spin_tree import balanced
from .pair_schmidt import pair_collective
from .operator_schmidt import collective_tree,WorkspaceLimit

def run(lib,output,fcidump=None):
    torch.set_num_threads(1);k=GroupedWigner(lib,allow_fallback=True)
    if fcidump:s,meta=IntegralColumns.fcidump(fcidump);N=meta['electrons']
    else:
        n=20;N=30;gen=torch.Generator().manual_seed(23);h=torch.randn(n,n,generator=gen,dtype=torch.float64);h=(h+h.T)/2;L=torch.randn(2,n,n,generator=gen,dtype=torch.float64);L=(L+L.transpose(1,2))/2;s=IntegralColumns.dense(h,torch.einsum('xpq,xrs->pqrs',L,L),0.)
    tt=time.perf_counter();H=weighted_tree(s,balanced(range(s.n)),k);data=dict(synthetic=fcidump is None,orbitals=s.n,electrons=N,operator=H.stats(),compile_seconds=time.perf_counter()-tt,pair=[])
    for b in (1e-5,1e-3,.01,.1):
        tt=time.perf_counter();z,r=pair_collective(H,electrons=N,budget=b,force=True);r['seconds']=time.perf_counter()-tt;data['pair'].append(r)
    try:
        tt=time.perf_counter();z,r=collective_tree(H,budget=1e-5,workspace=8_000_000);data['generic_gram']=dict(status='completed',seconds=time.perf_counter()-tt,**r)
    except WorkspaceLimit as exc:data['generic_gram']=dict(status='workspace_cap',reason=str(exc))
    Path(output).write_text(json.dumps(data,indent=2)+'\n');print(json.dumps({k:v for k,v in data.items() if k!='pair' and k!='generic_gram'}),flush=True);print([(r['budget'],r['bound'],[x['rank'] for x in r['blocks']]) for r in data['pair']],flush=True);print(data['generic_gram']['status'],flush=True)
    return data
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--fcidump');a.add_argument('--output',required=True);o=a.parse_args();run(o.library,o.output,o.fcidump)
