"""Small exact spin and Hubbard controls for solver regression benchmarks."""
import math
import torch
from .spin_tree import spin_site, orbital_site, balanced, chain
from .su2_dmrg import SU2TreeDMRG, ProductTerm, adaptive_su2_dmrg, molecular_su2_dmrg, _prepare
D=torch.float64
I=torch.eye(2,dtype=D);X=torch.tensor([[0.,1.],[1.,0.]],dtype=D);Z=torch.diag(torch.tensor([-1.,1.],dtype=D));J=torch.tensor([[0.,-1.],[1.,0.]],dtype=D)

def spin_pair(n,i,j):
    out=[]
    for coef,o in [(0.25,X),(-0.25,J),(0.25,Z)]:
        a=[I]*n;a[i]=a[j]=o;out.append(ProductTerm(coef,tuple(a)))
    return out

def dense(terms):
    ans=0
    for t in terms:
        v=t.operators[0]
        for w in t.operators[1:]:v=torch.kron(v.contiguous(),w.contiguous())
        ans=ans+t.coefficient*v
    return ans

def jw(n,factors):
    eye=I;z=-Z;a=torch.tensor([[0.,1.],[0.,0.]],dtype=D);r=[eye.clone() for _ in range(n)]
    for i,cr in factors:
        for j in range(i):r[j]=r[j]@z
        r[i]=r[i]@(a.T if cr else a)
    return tuple(r)

def hubbard(n,U=4.,edges=None):
    edges=edges or [(i,i+1) for i in range(n-1)];out=[]
    for i,j in edges:
        for s in range(2):
            for a,b in ((i,j),(j,i)):out.append(ProductTerm(-1.,jw(2*n,[(2*a+s,True),(2*b+s,False)])))
    for i in range(n):out.append(ProductTerm(U,jw(2*n,[(2*i,True),(2*i,False),(2*i+1,True),(2*i+1,False)])))
    return out

def dense_mpo(w):
    x=w.cores[0][0]
    for a in w.cores[1:]:x=torch.einsum('apq,abrs->bprqs',x,a).reshape(a.shape[1],x.shape[1]*a.shape[2],x.shape[2]*a.shape[3])
    return x[0]
