"""Independent sector FCI of compact published spatial integrals (chemists' convention).
Source: BenchmarkQC, asthanalab/BenchmarkQC; archived integral frame, 13
significant-digit packing. FeH is a deliberate frozen-occupied/truncated-virtual
subspace, NOT the full published CAS(9e,10o). Orbital locations unavailable;
unit-spaced index coordinates are proxies, not chemical geometry.
"""
import json,math,time
from pathlib import Path
from itertools import product,combinations
import numpy as np
import torch
from .spin_tree import SpinTree,orbital_site,SectorOperator,expect,trees
D=torch.float64

def unpack(row):
    n=row['n'];p=list((i,j) for i in range(n) for j in range(i+1));h=np.zeros((n,n));g=np.zeros((n,)*4)
    if len(row['h'])!=len(p) or len(row['g'])!=len(p)*(len(p)+1)//2:raise ValueError('bad integrals')
    for (i,j),v in zip(p,row['h']):h[i,j]=h[j,i]=v
    t=iter(row['g'])
    for a,(i,j) in enumerate(p):
        for k,l in p[:a+1]:
            v=next(t)
            for u,w in ((i,j),(j,i)):
                for x,y in ((k,l),(l,k)):g[u,w,x,y]=g[x,y,u,w]=v
    return h,g

def apply(b,ops,m):
    sign=1
    for i,create in reversed(ops):
        bit=1<<(m-1-i)
        if bool(b&bit)==create:return None,0
        sign*=(-1)**((b>>(m-i)).bit_count());b^=bit
    return b,sign

def sector(n,na,nb):
    return [sum(1<<(2*n-1-2*i) for i in a)+sum(1<<(2*n-2-2*i) for i in b) for a in combinations(range(n),na) for b in combinations(range(n),nb)]

def matrix(ids,n,terms):
    idx={b:i for i,b in enumerate(ids)};M=np.zeros((len(ids),len(ids)))
    for v,ops in terms:
        if abs(v)<1e-15:continue
        for j,b in enumerate(ids):
            c,s=apply(b,ops,2*n)
            if c in idx:M[idx[c],j]+=v*s
    return torch.tensor(M,dtype=D)

def spin_operator(ids,n,i,j):
    diag=[]
    for b in ids:
        a=lambda p:.5*(((b>>(2*n-1-2*p))&1)-((b>>(2*n-2-2*p))&1))
        diag.append(a(i)*a(j))
    return torch.diag(torch.tensor(diag,dtype=D))+matrix(ids,n,[(.5,[(2*i,1),(2*i+1,0),(2*j+1,1),(2*j,0)]),(.5,[(2*i+1,1),(2*i,0),(2*j,1),(2*j+1,0)])])

def reference(row):
    n=row['n'];na,nb=row['na'],row['nb'];ids=sector(n,na,nb);h,g=unpack(row)
    terms=[(h[p,q],[(2*p+s,1),(2*q+s,0)]) for p,q,s in product(range(n),range(n),range(2))]
    terms +=[(.5*g[p,q,r,s],[(2*p+a,1),(2*r+b,1),(2*s+b,0),(2*q+a,0)]) for p,q,r,s,a,b in product(range(n),range(n),range(n),range(n),range(2),range(2))]
    H=matrix(ids,n,terms);assert torch.allclose(H,H.T,atol=1e-11)
    local=[];occ=[]
    for i in range(n):
        p=torch.tensor([((b>>(2*n-1-2*i))&1)+((b>>(2*n-2-2*i))&1) for b in ids],dtype=D);occ.append(torch.diag(p));local.append(torch.diag(.75*(p==1).to(D)))
    pairs={(i,j):spin_operator(ids,n,i,j) for i,j in combinations(range(n),2)}
    S2=sum(local)+2*sum(pairs.values());j=row['twoS']/2;res=S2-j*(j+1)*torch.eye(len(ids),dtype=D)
    ev,U=torch.linalg.eigh(res);B=U[:,ev.abs()<1e-8];vals,V=torch.linalg.eigh(B.T@H@B);v=B@V[:,0]
    state=torch.zeros(4**n,dtype=D);state[ids]=v
    ops={'energy':SectorOperator(ids,H),'spin_residual':SectorOperator(ids,res@res),**{f'q{i}':SectorOperator(ids,o) for i,o in enumerate(occ)},**{f'spin{i}_{j}':SectorOperator(ids,o) for (i,j),o in pairs.items()}}
    return state,ops,float(vals[0])+row['ec'],len(ids),B.shape[1]

def mutual(state,n):
    y=state.reshape((4,)*n)
    def entropy(ids):
        m=y.permute(*ids,*[j for j in range(n) if j not in ids]).reshape(4**len(ids),-1);s=torch.linalg.svdvals(m).square();return float(-(s*s.clamp_min(1e-30).log2()).sum())
    s=[entropy((i,)) for i in range(n)];c=torch.zeros(n,n,dtype=D)
    for i,j in combinations(range(n),2):c[i,j]=c[j,i]=max(0,s[i]+s[j]-entropy((i,j)))
    return c

def run():
    rows=[]
    for row in json.loads(Path(__file__).with_name('metal_integrals.json').read_text()):
        start=time.perf_counter();n=row['n'];state,ops,E,dim,spin_dim=reference(row);print('reference',row['system'],E,dim,spin_dim,flush=True)
        if 'reference' in row:assert abs(E-row['reference'])<2e-8,(E,row['reference'])
        corr=mutual(state,n);cells=tuple((i,j) for i,j in combinations(range(n),2) if corr[i,j]>.02);x=torch.arange(n,dtype=D)[:,None];tol={k:1e-8 if k=='spin_residual' else 1e-5 if k=='energy' else 1e-4 for k in ops}
        target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb']);ref={k:expect(state,o).item() for k,o in ops.items()}
        allrows=[];best=None
        for t in trees(x,corr,cells,seeds=0):
            for cap in (1,2,4):
                try:m=SpinTree([orbital_site()]*n,t,state,target,cap)
                except ValueError as e:
                    if str(e).startswith(('target irrep','reference has')):continue
                    raise
                err,ok=m.fit(ops,ref,tol,steps=0);c=m.resources(x,cells,corr);obj=c['reduced_parameters']+.1*(c['geometry']+c['topology']+c['correlation']);rec=dict(tree=repr(t),cap=cap,feasible=ok,errors=err,objective=obj,**c);allrows.append(rec)
                if ok and (best is None or obj<best[0]):best=(obj,m,rec)
        if best is None:raise RuntimeError('no feasible tree '+row['system'])
        _,m,b=best;comp=m.compile_product();o=[torch.diag(torch.tensor([0.,1.,1.,2.],dtype=D))]+[torch.eye(4,dtype=D)]*(n-1);v=m.product_expectation(comp,o);assert abs(v-expect(m.state(),ops['q0']))<1e-10
        result=dict(system=row['system'],energy_hartree=E,published_reference=row.get('reference'),parent_reference=row.get('parent_reference'),determinant_dimension=dim,spin_sector_dimension=spin_dim,dense_state_coefficients=4**n,selected=b,candidates=len(allrows),feasible=sum(z['feasible'] for z in allrows),wall_s=time.perf_counter()-start,all=allrows)
        print(json.dumps({k:v for k,v in result.items() if k!='all'}),flush=True);rows.append(result)
    return rows
if __name__=='__main__':
    torch.set_num_threads(1);Path(__file__).with_name('metal_results.json').write_text(json.dumps(run(),indent=2)+'\n')
