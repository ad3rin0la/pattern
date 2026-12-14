"""Observable-controlled local modal solver for published pyrazine 4-mode LVC.
A parity-reduced CSR local block, NOT a tensor-train propagation benchmark.
Taylor defect includes leakage outside the retained occupation shell.
"""
import numpy as np, scipy.sparse as sp, time, json, argparse, pathlib, math
from scipy.sparse.linalg import expm_multiply
from itertools import product
from pyrazine import OMEGA,COUP,HBAR
G=np.asarray(COUP); w=np.asarray(OMEGA)

def build(dims,cut=None):
    # Every n determines electronic state by parity, S2 when n0 even.
    grid=np.indices(dims,dtype=np.int16).reshape(4,-1).T
    ids=np.arange(len(grid)); sel=ids if cut is None else ids[grid.sum(axis=1)<=cut]
    n=grid[sel].astype(np.int64); e=1-n[:,0]%2
    D=int(np.prod(dims)); idx=np.full(D,-1,dtype=np.int64);idx[sel]=np.arange(len(sel))
    strides=np.array([np.prod(dims[i+1:]) for i in range(4)],int)
    rows=[np.arange(len(sel))];cols=[rows[0]]; vals=[n@w+.5*w.sum()+.46165*(2*e-1)]
    br=[];bc=[];bv=[]
    for j in range(4):
        for sign in (-1,1):
            valid=(n[:,j]+sign>=0)&(n[:,j]+sign<dims[j]); src=np.flatnonzero(valid); dest=sel[src]+sign*strides[j]; d=idx[dest]
            g=G[j,e[src],1-e[src] if j==0 else e[src]]*np.sqrt((n[src,j]+(sign==1))/2.)
            keep=d>=0;rows.append(d[keep]);cols.append(src[keep]);vals.append(g[keep]);br.append(dest[~keep]);bc.append(src[~keep]);bv.append(g[~keep])
    H=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(sel),len(sel)))
    bd=np.concatenate(br); uniq,inv=np.unique(bd,return_inverse=True);B=sp.csr_matrix((np.concatenate(bv),(inv,np.concatenate(bc))),shape=(len(uniq),len(sel)))
    # dimensionless tuning coordinate operators (Q0 expectation zero by parity)
    qops=[]
    for j in range(1,4):
        src=np.flatnonzero(n[:,j]+1<dims[j]);dest=idx[sel[src]+strides[j]];keep=dest>=0;src=src[keep];dest=dest[keep]
        Q=sp.csr_matrix((np.sqrt((n[src,j]+1)/2.),(dest,src)),shape=H.shape);qops.append(Q+Q.T)
    return H,B,sel,e,qops

def obs(H,e,Q,x):
    return [float(np.vdot(x,H@x).real),float(np.vdot(x[e==1],x[e==1]).real),*[float(np.vdot(x,q@x).real) for q in Q]]

def ref(dims,T,dt):
    t=time.perf_counter();H,B,ids,e,Q=build(dims);setup=time.perf_counter()-t
    x=np.zeros(len(ids),complex);x[0]=1; times=np.linspace(0,T,round(T/dt)+1)
    t=time.perf_counter();xs=expm_multiply((-1j/HBAR)*H,x,start=0,stop=T,num=len(times),endpoint=True,traceA=(-1j/HBAR)*H.diagonal().sum());values=np.array([obs(H,e,Q,z) for z in xs]);sec=time.perf_counter()-t
    return xs,values,setup,sec

def adaptive(dims,T,dt=.5,outdt=2.,tol=.002,order=16):
    start=time.perf_counter();cut=5;H,B,ids,e,Q=build(dims,cut);x=np.zeros(len(ids),complex);x[0]=1;init=obs(H,e,Q,x)[0];err=0.;t=0.;hist=[];snaps=[];ntry=0;peak=0; setup_time=time.perf_counter()-start
    while t<T-1e-10:
        h=min(dt,T-t);alloc=(tol-err)*h/(T-t)
        while True:
            ntry+=1;E=float(np.vdot(x,H@x).real);v=x.copy();p=x.copy();leak=h/HBAR*np.linalg.norm(B@v);fact=-1j*h/HBAR
            for j in range(1,order+1):
                v=fact/j*(H@v-E*v);p+=v;leak+=h/(HBAR*(j+1))*np.linalg.norm(B@v)
            trunc=h/(HBAR*(order+1))*np.linalg.norm(H@v-E*v); norm=np.linalg.norm(p);bound=float(leak+trunc+abs(norm-1));y=p*np.exp(-1j*E*h/HBAR)/norm
            if bound<=alloc and abs(np.vdot(y,H@y).real-init)<=.002:break
            if leak>alloc*.25 and cut<sum(d-1 for d in dims):
                oldids=ids;cut=min(cut+2,sum(d-1 for d in dims));H,B,ids,e,Q=build(dims,cut);newx=np.zeros(len(ids),complex);newx[np.searchsorted(ids,oldids)]=x;x=newx
            else:
                h*=.5;alloc=(tol-err)*h/(T-t)
                if h<1e-5:raise RuntimeError('time step failed')
        t+=h;x=y;err+=bound;peak=max(peak,len(x));vls=obs(H,e,Q,x)
        hist.append(dict(t=t,cut=cut,dimension=len(x),bound=err,increment=bound,leakage=float(leak),time_defect=float(trunc),observables=vls))
        if abs(t/outdt-round(t/outdt))<1e-8:snaps.append((t,ids.copy(),x.copy()))
    elapsed=time.perf_counter()-start
    return hist,snaps,dict(adaptive_total=elapsed,adaptive_initial_setup=setup_time,adaptive_propagation=elapsed-setup_time,steps=len(hist),trials=ntry,peak_dimension=peak,final_dimension=len(x),final_bound=err,max_energy_drift=max(abs(r['observables'][0]-init) for r in hist))

def run(dims,T,outdt,dt,tol,order,reps=3):
    rr=[];ss=[];ar=[]; aa=[]
    for _ in range(reps):
        xs,values,st,sec=ref(dims,T,outdt);rr.append(sec);ss.append(st)
        hist,snaps,info=adaptive(dims,T,dt,outdt,tol,order);ar.append(info['adaptive_total']);aa.append(info['adaptive_propagation'])
    errs=[];oes=[]
    for t,ids,x in snaps:
        i=round(t/outdt);refx=xs[i];z=np.zeros_like(refx);z[ids]=x;err=float(np.linalg.norm(z-refx));r=min(hist,key=lambda r:abs(r['t']-t));assert err<=r['bound']+1e-9,(err,r['bound']);errs.append(err);oes.append(np.abs(np.array(r['observables'])-values[i]))
    assert abs(snaps[-1][0]-T)<1e-8
    res=dict(dims=dims,T=T,output_interval=outdt,dt=dt,tol=tol,order=order,full_sector_dim=math.prod(dims),reference_times=rr,reference_setup=ss,adaptive_times=ar,adaptive_propagation_times=aa,median_sparse=float(np.median(rr)),median_sparse_total=float(np.median(np.array(rr)+ss)),median_adaptive=float(np.median(ar)),median_adaptive_propagation=float(np.median(aa)),max_state_error=max(errs),max_observable_errors=np.max(oes,axis=0).tolist(),reference_observables=values.tolist(),reference_output_times=np.linspace(0,T,len(values)).tolist(),history=hist,**info)
    print({k:v for k,v in res.items() if k not in ('history','reference_observables','reference_output_times')},flush=True);return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dims',default='20,20,20,20');p.add_argument('--T',type=float,default=40);p.add_argument('--outdt',type=float,default=2);p.add_argument('--dt',type=float,default=1.);p.add_argument('--tol',type=float,default=.002);p.add_argument('--order',type=int,default=18);p.add_argument('--reps',type=int,default=1);p.add_argument('--output',required=True);a=p.parse_args();res=run(tuple(map(int,a.dims.split(','))),a.T,a.outdt,a.dt,a.tol,a.order,a.reps);pathlib.Path(a.output).write_text(json.dumps(res,indent=2))
