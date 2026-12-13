"""Fixed-occupation spin projection of a real spatial FCIDUMP, not full CAS.
Li/Chan Fe2S2 source: https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters
Input is user-provided FCIDUMP; no source archive redistributed by this loader.
"""
import json,re,math
from pathlib import Path
import torch
from .spin_tree import spin_site,balanced,chain
from .su2_dmrg import ProductTerm
from .reduced_engine import MatrixFreeSU2,observable_truncate


def project_fcidump(path,singles):
    text=Path(path).read_text();header,body=re.split(r'&END',text,maxsplit=1,flags=re.I)
    n=int(re.search(r'NORB\s*=\s*(\d+)',header,re.I)[1]);ne=int(re.search(r'NELEC\s*=\s*(\d+)',header,re.I)[1]);single=tuple(i-1 for i in singles)
    if len(set(single))!=len(single) or not all(0<=i<n for i in single) or 2*n-len(single)!=ne:raise ValueError('fixed singles and remaining doubles must give NELEC')
    h={};g={};core=0.;counts=[0,0,0]
    def key(i,j,k,l):return tuple(sorted((tuple(sorted((i,j))),tuple(sorted((k,l))))))
    for line in body.splitlines():
        if not line.strip():continue
        v,i,j,k,l=line.split();v=float(v.replace('D','E').replace('d','e'));i,j,k,l=map(int,(i,j,k,l))
        if i==j==k==l==0:core=v;counts[2]+=1
        elif k==l==0:h[tuple(sorted((i-1,j-1)))]=v;counts[1]+=1
        else:g[key(i-1,j-1,k-1,l-1)]=v;counts[0]+=1
    occ=[1 if i in single else 2 for i in range(n)];constant=core;couplings=[]
    J=lambda i,j:g.get(key(i,i,j,j),0.);K=lambda i,j:g.get(key(i,j,i,j),0.)
    for i in range(n):
        constant+=occ[i]*h.get((i,i),0.)+(J(i,i) if occ[i]==2 else 0.)
        for j in range(i):constant+=occ[i]*occ[j]*(J(i,j)-.5*K(i,j))
    for a,i in enumerate(single):
        for b,j in enumerate(single[:a]):couplings.append([b,a,-2*K(i,j)])
    return dict(norb=n,nelec=ne,counts=counts,core=core,constant=constant,single_orbitals=list(singles),couplings=couplings)


def spin_terms(row):
    n=len(row['single_orbitals']);I=torch.eye(2,dtype=torch.float64);X=torch.tensor([[0.,1.],[1.,0.]],dtype=I.dtype);Z=torch.diag(torch.tensor([-1.,1.],dtype=I.dtype));Y=torch.tensor([[0.,-1.],[1.,0.]],dtype=I.dtype)
    def pair(i,j):
        out=[]
        for c,o in ((.25,X),(-.25,Y),(.25,Z)):
            a=[I]*n;a[i]=a[j]=o;out.append(ProductTerm(c,tuple(a)))
        return out
    h=[ProductTerm(v*t.coefficient,t.operators) for i,j,v in row['couplings'] for t in pair(i,j)]
    return h,pair


def run_projection(row):
    import time
    from itertools import combinations
    torch.set_num_threads(1);n=len(row['single_orbitals']);H,pair=spin_terms(row)
    # Exact fixed-M=0 projected spin Hamiltonian (independent verification).
    ids=[sum(1<<i for i in c) for c in combinations(range(n),n//2)];ix={v:i for i,v in enumerate(ids)};M=torch.zeros(len(ids),len(ids),dtype=torch.float64);S2=.75*n*torch.eye(len(ids),dtype=M.dtype)
    def add(A,i,j,w):
        for k,b in enumerate(ids):
            same=((b>>i)&1)==((b>>j)&1);A[k,k]+=w*(.25 if same else -.25)
            if not same:A[ix[b^(1<<i)^(1<<j)],k]+=.5*w
    for i,j,v in row['couplings']:add(M,i,j,v)
    for i,j in combinations(range(n),2):add(S2,i,j,2.)
    e,U=torch.linalg.eigh(S2);Q=U[:,e.abs()<1e-9];exact=float(torch.linalg.eigvalsh(Q.T@M@Q)[0]);obs={'inter_fe_spin':sum([pair(i,j) for i in range(n//2) for j in range(n//2,n)],[])}
    t=time.perf_counter();m=MatrixFreeSU2([spin_site()]*n,balanced(range(n)),(0,0,0),cap=3,local_limit=500,local_elements=4_000_000);v=m.sweep(H,6);seconds=time.perf_counter()-t
    z,report=observable_truncate(m,H,1,observables=obs,tolerances={'inter_fe_spin':1e-4},energy_tol=1e-5)
    return dict(projected_singlet_dimension=Q.shape[1],fixed_M_dimension=len(ids),exact_projected_energy=exact+row['constant'],dmrg_projected_energy=v+row['constant'],dmrg_error=abs(v-exact),full_CAS_energy=row.get('full_CAS_active_energy'),gap_to_full=(exact+row['constant']-row['full_CAS_active_energy']) if 'full_CAS_active_energy' in row else None,seconds=seconds,matvecs=m.matvecs,max_local_dimension=m.max_local_dimension,reference_resources=m.resources(torch.arange(n,dtype=M.dtype)[:,None]),truncated_resources=z.resources(torch.arange(n,dtype=M.dtype)[:,None]),truncation=report)
