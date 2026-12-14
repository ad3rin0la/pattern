"""Quantics Fig 6 four-mode pyrazine LVC; eV, fs, dimensionless Q."""
import numpy as np, torch, time, json, argparse, pathlib
from scipy.sparse import csr_matrix,kron
from scipy.sparse.linalg import expm_multiply
from tope.quantum.perc.electron_nuclear import ProductTerm, TensorTrain, Controls, Observable, HBAR
from tope.quantum.perc.electron_nuclear_mpo import MPOHamiltonian, ReuseAdaptiveEN
from functools import reduce
torch.set_num_threads(1)
OMEGA=[.09357,.0740,.1273,.1568]
COUP=[[[0,.1825],[.1825,0]],[[-.0964,0],[0,.1194]],[[.0470,0],[0,.2012]],[[.1594,0],[0,.0484]]]
def fixture(m):
    dims=(2,)+(m,)*4; eye=[torch.eye(d,dtype=torch.float64) for d in dims]
    def term(siteops):
        ops=eye.copy()
        for i,o in siteops.items():ops[i]=torch.as_tensor(o,dtype=torch.float64)
        return ProductTerm(1.,tuple(ops))
    terms=[term({0:np.diag([-.46165,.46165])})]; obs=[Observable('S2',(term({0:np.diag([0,1])}),),.002,1.)]
    for i,(w,g) in enumerate(zip(OMEGA,COUP),1):
        q=np.diag(np.sqrt(np.arange(1,m)/2),1);q+=q.T
        terms += [term({i:np.diag(w*(np.arange(m)+.5))}),term({0:g,i:q})]
        obs.append(Observable('Q'+str(i),(term({i:q}),),.04,2*np.linalg.norm(q,2)))
    vecs=[torch.tensor([0.,1.],dtype=torch.complex128)]+[torch.eye(m,dtype=torch.complex128)[0] for _ in range(4)]
    return terms,TensorTrain.product(vecs),obs
def dense(x):
    a=x.cores[0][0]
    for c in x.cores[1:]:a=torch.tensordot(a,c,dims=([-1],[0]))
    return a[...,0].detach().numpy().ravel()
def matrix(terms):
    return sum((reduce(lambda a,b:kron(a,b,format='csr'),(csr_matrix(o.numpy()) for o in t.operators))*t.coefficient for t in terms))
def sparse(m,T,outdt):
    terms,x,obs=fixture(m); ts=time.perf_counter();H=matrix(terms).real
    ids=np.arange(2*m**4);e=ids//m**4;v=(ids//m**3)%m;inds=ids[(e+v)%2==1];H=H[inds][:,inds];v0=np.zeros(len(inds),complex);v0[np.searchsorted(inds,m**4)]=1
    setup=time.perf_counter()-ts; times=np.linspace(0,T,round(T/outdt)+1);ts=time.perf_counter()
    states=expm_multiply(-1j/HBAR*H,v0,start=0,stop=T,num=len(times),endpoint=True,traceA=-1j/HBAR*H.diagonal().sum())
    pop=(abs(states[:,inds>=m**4])**2).sum(axis=1); elapsed=time.perf_counter()-ts
    return times,inds,states,pop,dict(sparse_setup=setup,sparse_time=elapsed,sector_dim=len(inds),nnz=H.nnz)
def run(m,T,dt,outdt,cap,tol,order):
    terms,x,obs=fixture(m); ts=time.perf_counter();H=MPOHamiltonian(terms,1);solver=ReuseAdaptiveEN(H,obs,Controls(state_tolerance=tol,schmidt_tolerance=tol,energy_tolerance=.002,order=order,max_rank=cap));setup=time.perf_counter()-ts
    records=[]; saved=[]; ts=time.perf_counter()
    def cb(y,r):
        records.append(r)
        if abs(r['t']/outdt-round(r['t']/outdt))<1e-8: saved.append((r['t'],y))
        if len(records)%20==0:print('TT',m,'t',r['t'],'bound',r['bound'],'ranks',r['ranks'],'elapsed',time.perf_counter()-ts,flush=True)
    y,hist=solver.run(x,T,dt,callback=cb);elapsed=time.perf_counter()-ts
    print('TT finished',m,T,elapsed,flush=True)
    times,inds,states,pop,rs=sparse(m,T,outdt);errors=[];pops=[]
    for t,z in saved:
        idx=round(t/outdt);arr=dense(z);w=arr[inds];ref=states[idx];leak=np.linalg.norm(np.delete(arr,inds));err=float(np.hypot(np.linalg.norm(w-ref),leak));r=min(hist,key=lambda a:abs(a['t']-t));errors.append(err);pops.append(abs(r['observables']['S2']-pop[idx]));assert err<=r['bound']+1e-8,(err,r['bound'])
    assert abs(saved[-1][0]-T)<1e-8
    res=dict(m=m,T=T,dt=dt,order=order,rank_cap=cap,tolerance=tol,tt_setup=setup,tt_time=elapsed,mpo_parameters=H.mpo_parameters,mpo_ranks=H.mpo_ranks,operator_error=H.operator_error,full_dim=2*m**4,steps=len(hist),trials=sum(r['attempts'] for r in hist),max_state_error=max(errors),max_population_error=max(pops),final_bound=hist[-1]['bound'],max_energy_drift=max(r['energy_error'] for r in hist),max_ranks=[max(r['ranks'][i] for r in hist) for i in range(4)],final_parameters=y.parameters,reference_pop=pop.tolist(),reference_times=times.tolist(),history=hist,**rs)
    print({k:v for k,v in res.items() if k not in ('history','reference_pop','reference_times')},flush=True);return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--m',type=int,default=12);p.add_argument('--T',type=float,default=20);p.add_argument('--dt',type=float,default=.5);p.add_argument('--outdt',type=float,default=2);p.add_argument('--cap',type=int,default=32);p.add_argument('--tol',type=float,default=.002);p.add_argument('--order',type=int,default=8);p.add_argument('--output',required=True);a=p.parse_args();r=run(a.m,a.T,a.dt,a.outdt,a.cap,a.tol,a.order);pathlib.Path(a.output).write_text(json.dumps(r,indent=2))
