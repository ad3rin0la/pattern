"""All-orbital but paired-only singlet CI; NOT full CAS or DMRG.

Reads the exact spatial FCIDUMP integrals needed by P_0 H P_0. The
projected residual certifies only the seniority-zero eigenproblem.
"""
from itertools import combinations
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
from .direct_integrals import IntegralColumns


def paired_matrix(source,electrons,*,max_dimension=100_000,max_entries=10_000_000):
    n=source.n
    if electrons%2 or not 0<=electrons<=2*n:raise ValueError('even electron count required')
    m=electrons//2;dim=math.comb(n,m);nnz=dim*(1+m*(n-m))
    if dim>max_dimension or nnz>max_entries:raise ValueError('paired CI resource cap')
    h=np.asarray(source.h);J=np.zeros((n,n));K=J.copy()
    pair=lambda i,j:max(i,j)*(max(i,j)+1)//2+min(i,j)
    for i in range(n):
        col=np.asarray(source.column(pair(i,i)))
        for j in range(n):J[j,i]=col[pair(j,j)];K[i,j]=float(source.diagonal[pair(i,j)])
    occ=list(combinations(range(n),m));masks=[sum(1<<i for i in a) for a in occ];idx={v:i for i,v in enumerate(masks)}
    vals=np.empty(nnz);cols=np.empty(nnz,dtype=np.int32);ptr=np.arange(dim+1,dtype=np.int64)*(1+m*(n-m));p=0
    for t,(a,bits) in enumerate(zip(occ,masks)):
        e=float(source.constant)+sum(2*h[i,i]+J[i,i] for i in a)+sum(4*J[i,j]-2*K[i,j] for i,j in combinations(a,2));vals[p]=e;cols[p]=t;p+=1
        for i in a:
            for j in range(n):
                if not bits>>j&1:cols[p]=idx[bits^(1<<i)^(1<<j)];vals[p]=K[i,j];p+=1
    return csr_matrix((vals,cols,ptr),shape=(dim,dim))


def solve_pairs(source,electrons,*,tol=1e-10,maxiter=1000,**kw):
    H=paired_matrix(source,electrons,**kw);d=H.shape[0];initial=np.zeros(d);initial[H.diagonal().argmin()]=1.
    if d==1:return dict(dimension=1,energy=float(H[0,0]),projected_residual=0.,converged=True)
    e,v=eigsh(H,k=1,which='SA',v0=initial,tol=tol,maxiter=maxiter);psi=v[:,0];energy=float(psi@(H@psi));res=float(np.linalg.norm(H@psi-energy*psi));return dict(dimension=d,energy=energy,projected_residual=res,converged=res<=max(tol*100,1e-8))

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('fcidump');p.add_argument('--tol',type=float,default=1e-10);a=p.parse_args();s,m=IntegralColumns.fcidump(a.fcidump);print(json.dumps(solve_pairs(s,m['electrons'],tol=a.tol),indent=2))
