"""Isolated-process CPU timing/RSS for exact disconnected singlet control."""
import json,math,resource,subprocess,sys,time,platform
from pathlib import Path
import torch
from .spin_tree import SpinTree,spin_site
D=torch.float64

def child(n,mode):
    torch.set_num_threads(1);base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    s=torch.tensor([0.,1.,-1.,0.],dtype=D)/math.sqrt(2);z=torch.tensor([-1.,1.],dtype=D);w=torch.kron(z,z)
    if mode=='dense':
        ref=s
        for _ in range(n//2-1):ref=torch.kron(ref,s)
        def work():return (ref.square().reshape(4,-1)*w[:,None]).sum()
    else:
        m=SpinTree([spin_site()]*2,(0,1),s);comp=m.compile_product();ops=[torch.diag(z)]*2
        def work():return m.product_expectation(comp,ops)
    for _ in range(2):assert abs(float(work())+1)<1e-8
    t=[]
    for _ in range(7):
        a=time.perf_counter_ns();work();t.append((time.perf_counter_ns()-a)/1e3)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(n=n,mode=mode,median_us=sorted(t)[len(t)//2],baseline_rss_kib=base,peak_rss_kib=peak,incremental_peak_kib=max(0,peak-base))
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(int(sys.argv[1]),sys.argv[2])))
    else:
        rows=[]
        for n in (16,20,24):
            d,t=[json.loads(subprocess.check_output([sys.executable,'-m',__package__+'.hardware_peak',str(n),m])) for m in ('dense','tree')];rows.append(dict(n=n,dense=d,tree=t,speedup=d['median_us']/t['median_us']));print(rows[-1],flush=True)
        Path(__file__).with_name('hardware_peak_results.json').write_text(json.dumps(rows,indent=2)+'\n')
