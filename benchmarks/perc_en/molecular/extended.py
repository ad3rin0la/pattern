"""Reduced 8-mode Krempl pyrazine LVC: 4 primary + first 4 model-bath modes.
Parameters from Table 2 https://jianliugroup-pku.github.io/GroupPage/tutorial-nadbms/tutorial-nadbms.html
This is not the full ab initio 24-mode quadratic Hamiltonian.
"""
import numpy as np, scipy.sparse as sp, torch, time, json, pathlib,argparse,math
from scipy.sparse.linalg import expm_multiply
from tope.quantum.perc.electron_nuclear import ProductTerm, TensorTrain, Controls, Observable, HBAR
from tope.quantum.perc.electron_nuclear_mpo import MPOHamiltonian, ReuseAdaptiveEN
from pyrazine import dense
W=np.array([.0936,.074,.1273,.1568,.1347,.3431,.1157,.3242]); G=np.array([[[0,.1825],[.1825,0]],[[-.0964,0],[0,.1194]],[[.047,0],[0,.2012]],[[.1594,0],[0,.0484]]]+[[[g,0],[0,-g]] for g in [.0308,.0782,.0261,.0717]])
DELTA=.4617

def fixture(dims):
 ds=(2,)+dims;eye=[torch.eye(d,dtype=torch.float64) for d in ds]
 def term(dic):
  ops=eye.copy()
  for i,o in dic.items():ops[i]=torch.as_tensor(o,dtype=torch.float64)
  return ProductTerm(1.,tuple(ops))
 ts=[term({0:np.diag([-DELTA,DELTA])})];obs=[Observable('S2',(term({0:np.diag([0,1])}),),.002,1.)]
 for i,(d,w,g) in enumerate(zip(dims,W,G),1):
  q=np.diag(np.sqrt(np.arange(1,d)/2),1);q+=q.T
  ts += [term({i:np.diag(w*(np.arange(d)+.5))}),term({0:g,i:q})]
  if i==2:obs.append(Observable('Q6a',(term({i:q}),),.04,2*np.linalg.norm(q,2)))
 vs=[torch.tensor([0.,1.],dtype=torch.complex128)]+[torch.eye(d,dtype=torch.complex128)[0] for d in dims]
 return ts,TensorTrain.product(vs),obs

def ref(dims,T,outdt):
 t=time.perf_counter();D=math.prod(dims);ids=np.arange(D,dtype=np.int64);strides=np.array([math.prod(dims[i+1:]) for i in range(len(dims))]);e=1-(ids//strides[0])%dims[0]%2
 diagonal=np.ones(D)*(.5*W.sum())+DELTA*(2*e-1)
 rows=[];cols=[];vals=[];qmat=None
 for j,(d,w,g,s) in enumerate(zip(dims,W,G,strides)):
  n=ids//s%d;diagonal+=w*n;src=ids[n+1<d];dest=src+s;fac=np.sqrt((n[src]+1)/2.);val=g[e[src],1-e[src] if j==0 else e[src]]*fac
  rows.extend((dest,src));cols.extend((src,dest));vals.extend((val,val))
  if j==1:
   Q=sp.csr_matrix((fac,(dest,src)),shape=(D,D));qmat=Q+Q.T
 rows.append(ids);cols.append(ids);vals.append(diagonal);H=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(D,D));del rows,cols,vals
 setup=time.perf_counter()-t;x=np.zeros(D,complex);x[0]=1;ts=np.linspace(0,T,round(T/outdt)+1);t=time.perf_counter();xs=expm_multiply(-1j/HBAR*H,x,start=0,stop=T,num=len(ts),endpoint=True,traceA=-1j/HBAR*diagonal.sum());obs=np.array([[np.vdot(z,H@z).real,np.sum(abs(z[e==1])**2),np.vdot(z,qmat@z).real] for z in xs]);runtime=time.perf_counter()-t
 return xs,e,obs,dict(sparse_setup=setup,sparse_time=runtime,sector_dim=D,nnz=H.nnz)

def run(dims,T,dt,outdt,cap,tol):
 ts,x,obs=fixture(dims);t=time.perf_counter();H=MPOHamiltonian(ts,1);s=ReuseAdaptiveEN(H,obs,Controls(state_tolerance=tol,schmidt_tolerance=tol,energy_tolerance=.002,order=8,max_rank=cap));setup=time.perf_counter()-t
 snaps=[];count=0;t=time.perf_counter()
 def cb(z,r):
  nonlocal count
  count+=1
  if abs(r['t']/outdt-round(r['t']/outdt))<1e-8:snaps.append((r['t'],z))
  if count%8==0:print('t',r['t'],'ranks',r['ranks'],'elapsed',time.perf_counter()-t,flush=True)
 y,hist=s.run(x,T,dt,callback=cb);rt=time.perf_counter()-t;print('TT done',rt,flush=True)
 xs,e,values,info=ref(dims,T,outdt);D=math.prod(dims);ids=np.arange(D);idx=e*D+ids;other=(1-e)*D+ids;errs=[];op=[]
 for tt,z in snaps:
  i=round(tt/outdt);a=dense(z);err=float(np.hypot(np.linalg.norm(a[idx]-xs[i]),np.linalg.norm(a[other])));r=min(hist,key=lambda r:abs(r['t']-tt));assert err<=r['bound']+1e-9,(err,r['bound']);errs.append(err);op.append([abs(r['observables']['S2']-values[i,1]),abs(r['observables']['Q6a']-values[i,2])])
 assert abs(snaps[-1][0]-T)<1e-8
 res=dict(dims=dims,T=T,dt=dt,tt_setup=setup,tt_time=rt,full_dim=2*D,mpo_parameters=H.mpo_parameters,mpo_ranks=H.mpo_ranks,operator_error=H.operator_error,final_parameters=y.parameters,steps=len(hist),trials=sum(r['attempts'] for r in hist),final_bound=hist[-1]['bound'],max_state_error=max(errs),max_observable_errors=np.max(op,axis=0).tolist(),max_energy_drift=max(r['energy_error'] for r in hist),history=hist,reference_observables=values.tolist(),**info);print({k:v for k,v in res.items() if k not in ('history','reference_observables')},flush=True);return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dims',default='8,8,8,8,3,3,3,3');p.add_argument('--T',type=float,default=8);p.add_argument('--dt',type=float,default=.5);p.add_argument('--outdt',type=float,default=2);p.add_argument('--cap',type=int,default=24);p.add_argument('--tol',type=float,default=.002);p.add_argument('--output',required=True);a=p.parse_args();r=run(tuple(map(int,a.dims.split(','))),a.T,a.dt,a.outdt,a.cap,a.tol);pathlib.Path(a.output).write_text(json.dumps(r,indent=2))
