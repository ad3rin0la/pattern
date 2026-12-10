"""Native molecular Hamiltonian and MPS RDMs in interleaved spin-orbital order.

Spatial ERIs use chemists' convention. Product terms are not compressed MPOs.
Exact U(1)xU(1) sector sweeps use matrix-free local Lanczos through SciPy.
"""
from itertools import product
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator,eigsh
from .mps_solver import ProductTerm,fermion_string,expectation


def molecular_terms(h,eri,*,threshold=0.):
    n=len(h);m=2*n
    if h.shape!=(n,n) or eri.shape!=(n,n,n,n) or threshold<0:
        raise ValueError("invalid spatial integrals")
    def term(c,f):
        return ProductTerm(c.item(),fermion_string(m,f,dtype=h.dtype,device=h.device))
    terms=[]
    for p,q in product(range(n),repeat=2):
        if abs(h[p,q])>threshold:
            for s in range(2):
                terms.append(term(h[p,q],[(2*p+s,True),(2*q+s,False)]))
    for p,q,r,s in product(range(n),repeat=4):
        v=.5*eri[p,q,r,s]
        if abs(v)>threshold:
            for a,b in product(range(2),repeat=2):
                terms.append(term(v,[(2*p+a,True),(2*r+b,True),(2*s+b,False),(2*q+a,False)]))
    if not terms: terms.append(ProductTerm(0.,tuple(torch.eye(2,dtype=h.dtype,device=h.device) for _ in range(m))))
    return tuple(terms)


def ao_to_mo(h,eri,C):
    return C.T@h@C,torch.einsum("pqrs,pa,qb,rc,sd->abcd",eri,C,C,C,C)


def reduced_density_matrices(tensors,*,two_body=True,max_spin_orbitals=16):
    """gamma[p,q]=<a†p aq>; Gamma[p,q,r,s]=<a†p a†q as ar>."""
    n=len(tensors);ref=tensors[0]
    if n>max_spin_orbitals: raise ValueError("RDM output size cap exceeded")
    def value(f):
        return expectation(tensors,[ProductTerm(1.,fermion_string(n,f,dtype=ref.dtype,device=ref.device))])
    one=ref.new_zeros((n,n))
    for p,q in product(range(n),repeat=2): one[p,q]=value([(p,True),(q,False)])
    if not two_body: return one,None
    two=ref.new_zeros((n,)*4)
    for p,q,r,s in product(range(n),repeat=4):
        if p!=q and r!=s:
            two[p,q,r,s]=value([(p,True),(q,True),(s,False),(r,False)])
    return one,two


def _local_terms(tensors,terms,i):
    a=tensors[i];out=[]
    for term in terms:
        left=a.new_ones((1,1));right=a.new_ones((1,1))
        for t,o in zip(tensors[:i],term.operators[:i]):
            left=torch.einsum("ab,api,pq,bqj->ij",left,t.conj(),o,t)
        for t,o in reversed(list(zip(tensors[i+2:],term.operators[i+2:]))):
            right=torch.einsum("api,pq,bqj,ij->ab",t.conj(),o,t,right)
        out.append((term.coefficient,left,term.operators[i],term.operators[i+1],right))
    return out


def _add(a,b): return (a[0]+b[0],a[1]+b[1])
def _sub(a,b): return (a[0]-b[0],a[1]-b[1])
def _occ(i,p): return (p,0) if i%2==0 else (0,p)


def sector_dmrg(terms,occupations,*,bond_dim=32,sweeps=8,tolerance=1e-9,local_limit=50000):
    """Real CPU exact N_alpha,N_beta MPS sweeps, interleaved spin sites.

    Assumes Hamiltonian preserves both particle counts. Sector block SVD
    retains symmetry; local matvecs do not form a dense effective matrix.
    Product terms and dense local tensors limit scaling; not SU(2) adapted.
    """
    terms=tuple(terms);n=len(occupations)
    if n<2 or not terms or any(p not in (0,1) for p in occupations) or min(bond_dim,sweeps,local_limit)<1:
        raise ValueError("invalid sector problem")
    ref=terms[0].operators[0]
    if ref.dtype!=torch.float64 or ref.device.type!="cpu": raise ValueError("real CPU float64 required")
    if any(len(t.operators)!=n or any(o.shape!=(2,2) or o.dtype!=ref.dtype or o.device!=ref.device for o in t.operators) for t in terms):
        raise ValueError("inconsistent product terms")
    bonds=[[(0,0)]];tensors=[]
    for i,p in enumerate(occupations):
        a=ref.new_zeros(1,2,1);a[0,p,0]=1;tensors.append(a)
        bonds.append([_add(bonds[-1][0],_occ(i,p))])
    history=[]
    for _ in range(sweeps):
        for forward in (True,False):
            for i in (range(n-1) if forward else range(n-2,-1,-1)):
                dl=len(bonds[i]);dr=len(bonds[i+2])
                shape=(dl,2,2,dr);size=dl*4*dr
                if size>local_limit: raise ValueError("local tensor exceeds cap")
                rows=[_add(a,_occ(i,p)) for a in bonds[i] for p in range(2)]
                cols=[_sub(b,_occ(i+1,q)) for q in range(2) for b in bonds[i+2]]
                indices=torch.tensor([r*len(cols)+c for r,a in enumerate(rows) for c,b in enumerate(cols) if a==b],dtype=torch.long)
                if not len(indices): raise RuntimeError("empty sector")
                local=_local_terms(tensors,terms,i)
                def matvec(v):
                    x=ref.new_zeros(size);x[indices]=torch.as_tensor(v,dtype=ref.dtype)
                    x=x.reshape(shape);y=torch.zeros_like(x)
                    for w,L,A,B,R in local:
                        y+=w*torch.einsum("ab,pq,rs,ij,bqsj->apri",L,A,B,R,x)
                    return y.flatten()[indices].detach().numpy()
                if len(indices)==1:
                    vec=np.ones(1)
                elif len(indices)==2:
                    dense=np.column_stack([matvec(v) for v in np.eye(2)])
                    _,ev=np.linalg.eigh(dense);vec=ev[:,0]
                else:
                    op=LinearOperator((len(indices),len(indices)),matvec=matvec,dtype=np.float64)
                    _,ev=eigsh(op,k=1,which="SA",tol=tolerance);vec=ev[:,0]
                x=ref.new_zeros(size);x[indices]=torch.from_numpy(vec);x=x.reshape(dl*2,2*dr)
                blocks=[];singular=[]
                for charge in sorted(set(rows)&set(cols)):
                    rr=[j for j,q in enumerate(rows) if q==charge];cc=[j for j,q in enumerate(cols) if q==charge]
                    u,s,vh=torch.linalg.svd(x[rr][:,cc],full_matrices=False)
                    blocks.append((charge,rr,cc,u,s,vh))
                    singular.extend((float(v),len(blocks)-1,j) for j,v in enumerate(s))
                keep=sorted(singular,reverse=True)[:bond_dim]
                norm=sum(v*v for v,_,_ in keep)**.5
                if norm==0: raise RuntimeError("zero retained norm")
                U=ref.new_zeros(dl*2,len(keep));V=ref.new_zeros(len(keep),2*dr);charges=[]
                for idx,(v,k,j) in enumerate(keep):
                    charge,rr,cc,u,s,vh=blocks[k]
                    U[rr,idx]=u[:,j]*(1 if forward else v/norm)
                    V[idx,cc]=vh[j]*(v/norm if forward else 1)
                    charges.append(charge)
                tensors[i]=U.reshape(dl,2,len(keep));tensors[i+1]=V.reshape(len(keep),2,dr);bonds[i+1]=charges
        e=expectation(tensors,terms).real;history.append(e)
        if len(history)>1 and abs(history[-1]-history[-2])<tolerance: break
    return history[-1],tensors,history
