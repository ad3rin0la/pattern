"""Integral-column Cholesky and spin-summed complementary-channel MPOs.

Real chemists' ERIs in an orthonormal spatial basis. A column provider avoids
allocating a four-index integral tensor. Density-factor squares are streamed
as separate MPO components; no four-index fermionic product-term expansion.
The pair metric must be PSD. This is a factorized density-channel approach,
not a fully spin-adapted QC-DMRG complementary-operator implementation.
"""
from dataclasses import dataclass
import math,re
from pathlib import Path
import torch
from .su2_dmrg import _MPO,D

@dataclass(frozen=True)
class IntegralColumns:
    h:torch.Tensor
    diagonal:torch.Tensor
    column:object
    constant:float=0.
    @property
    def n(self):return len(self.h)
    @classmethod
    def dense(cls,h,g,constant=0.):
        h=torch.as_tensor(h,dtype=D);g=torch.as_tensor(g,dtype=D);n=len(h)
        if h.shape!=(n,n) or g.shape!=(n,)*4:raise ValueError('integral dimensions')
        pairs=[(i,j) for i in range(n) for j in range(i+1)]
        return cls(h,torch.stack([g[i,j,i,j] for i,j in pairs]),lambda k:torch.stack([g[i,j,*pairs[k]] for i,j in pairs]),constant)
    @classmethod
    def fcidump(cls,path):
        """Read real restricted FCIDUMP; sparse unordered pair-pair records."""
        with open(path) as f:
            head=''
            for line in f:
                head+=line
                if '&END' in line.upper() or '/' in line:break
            n=int(re.search(r'NORB\s*=\s*(\d+)',head,re.I)[1]);N=int(re.search(r'NELEC\s*=\s*(\d+)',head,re.I)[1]);M=int(re.search(r'MS2\s*=\s*(-?\d+)',head,re.I)[1])
            h=torch.zeros(n,n,dtype=D);rows={};ec=0.
            def idx(i,j):i,j=max(i,j)-1,min(i,j)-1;return i*(i+1)//2+j
            for line in f:
                if not line.strip():continue
                a,i,j,k,l=line.split();v=float(a.replace('D','E').replace('d','e'));i,j,k,l=map(int,(i,j,k,l))
                if not math.isfinite(v) or min(i,j,k,l)<0 or max(i,j,k,l)>n:raise ValueError('invalid FCIDUMP record')
                if i==j==k==l==0:ec=v
                elif k==l==0 and i and j:h[i-1,j-1]=h[j-1,i-1]=v
                elif min(i,j,k,l)>0:
                    a,b=idx(i,j),idx(k,l);key=max(a,b),min(a,b)
                    if key in rows and abs(rows[key]-v)>1e-12:raise ValueError('conflicting ERI record')
                    rows[key]=v
                else:raise ValueError('unsupported FCIDUMP record')
        p=n*(n+1)//2
        def col(k):return torch.tensor([rows.get((max(i,k),min(i,k)),0.) for i in range(p)],dtype=D)
        return cls(h,torch.tensor([rows.get((i,i),0.) for i in range(p)],dtype=D),col,ec),dict(electrons=N,twoM=M,records=len(rows))

@dataclass(frozen=True)
class DensityFactors:
    h:torch.Tensor
    factors:tuple
    constant:float
    residual_diagonal_max:float
    residual_trace:float
    columns_read:int
    converged:bool

def pivoted_columns(source,*,tol=1e-9,max_rank=None,negative_tol=1e-9):
    """Pivoted Cholesky on unordered spatial pairs; no four-index expansion.

    For a PSD residual, every residual entry is bounded by its maximum diagonal.
    This is not a many-electron energy error bound. A capped unconverged
    factorization is explicitly reported, never silently accepted by default.
    """
    h=source.h;n=len(h);p=n*(n+1)//2;d=source.diagonal.clone().to(D)
    if d.shape!=(p,) or not torch.isfinite(d).all() or float(d.min())<-negative_tol or tol<0 or max_rank is not None and max_rank<1:raise ValueError('invalid PSD controls')
    if h.shape!=(n,n) or not torch.isfinite(h).all() or not torch.allclose(h,h.T,atol=1e-12):raise ValueError('real symmetric h required')
    cols=[];d=d.clamp_min(0)
    for _ in range(p if max_rank is None else min(p,max_rank)):
        k=int(d.argmax());pivot=float(d[k])
        if pivot<=tol:break
        v=torch.as_tensor(source.column(k),dtype=D).clone()
        if v.shape!=(p,) or not torch.isfinite(v).all():raise ValueError('invalid integral column')
        if cols:
            L=torch.stack(cols,1);v-=L@L[k]
        if abs(float(v[k])-pivot)>max(negative_tol,1e-8*pivot):raise ValueError('inconsistent diagonal/column')
        v/=math.sqrt(pivot);cols.append(v);d-=v.square()
        if float(d.min())<-negative_tol:raise ValueError('pair metric is not PSD within tolerance')
        d=d.clamp_min(0)
    pairs=torch.tril_indices(n,n);out=[]
    for x in cols:
        L=torch.zeros_like(h);L[pairs[0],pairs[1]]=x;L[pairs[1],pairs[0]]=x;out.append(L)
    return DensityFactors(h,tuple(out),source.constant,float(d.max()),float(d.sum()),len(cols),float(d.max())<=tol)

def one_body_channels(a,*,fixed_channels=False):
    """Direct O(n)-bond finite-state MPO for sum_{pq,s} a[p,q] c†ps c_qs.

    Prefix channels encode an open creation/annihilation at a previous spin
    orbital; a parity string propagates until the complementary endpoint.
    No list of individual hopping product terms is created.
    """
    a=torch.as_tensor(a,dtype=D);n=len(a);m=2*n
    if a.shape!=(n,n) or not torch.isfinite(a).all():raise ValueError('invalid one-body integrals')
    I=torch.eye(2,dtype=D);Z=torch.diag(torch.tensor([1.,-1.],dtype=D));ann=torch.tensor([[0.,1.],[0.,0.]],dtype=D);occ=ann.T@ann
    # only same-spin open channels with a nonzero future endpoint
    def states(k):
        if k==0:return ('start',)
        if k==m:return ('done',)
        return ('start','done',*((i,t) for i in range(k) for t in (0,1) if any(j%2==i%2 and (fixed_channels or (a[i//2,j//2] if t==0 else a[j//2,i//2])!=0) for j in range(k,m))))
    W=[]
    for j in range(m):
        L,R=states(j),states(j+1);x=torch.zeros(len(L),len(R),2,2,dtype=D)
        def add(l,r,v):
            if l in L and r in R:x[L.index(l),R.index(r)]+=v
        add('start','start',I);add('done','done',I);add('start','done',a[j//2,j//2]*occ)
        add('start',(j,0),ann.T@Z);add('start',(j,1),Z@ann)
        for s in L:
            if isinstance(s,tuple):
                i,t=s;add(s,s,Z)
                if i%2==j%2:add(s,'done',(a[i//2,j//2]*ann if t==0 else a[j//2,i//2]*ann.T))
        W.append(x)
    # group alpha/beta sites using the same physical order as native DMRG
    return _MPO(tuple(torch.einsum('abpq,bcrs->acprqs',x,y).reshape(x.shape[0],y.shape[1],4,4) for x,y in zip(W[::2],W[1::2])))

@torch.no_grad()
def round_mpo(w,tol=1e-12,max_rank=None):
    """Exact or explicitly tolerance-bounded TT rounding; reject cap violation."""
    a=[x.clone() for x in w.cores];err2=0.;budget=tol**2/max(1,len(a)-1)
    for i in range(len(a)-1):
        l,r,d,e=a[i].shape;q,b=torch.linalg.qr(a[i].permute(0,2,3,1).reshape(l*d*e,r),mode='reduced');a[i]=q.reshape(l,d,e,-1).permute(0,3,1,2);a[i+1]=torch.einsum('ab,bcij->acij',b,a[i+1])
    for i in range(len(a)-1,0,-1):
        l,r,d,e=a[i].shape;u,s,v=torch.linalg.svd(a[i].reshape(l,-1),full_matrices=False);k=len(s)
        while k>1 and float(s[k-1:].square().sum())<=budget:k-=1
        if max_rank is not None and k>max_rank:raise ValueError('MPO rank cap exceeds rounding tolerance')
        err2+=float(s[k:].square().sum());a[i]=v[:k].reshape(k,r,d,e);a[i-1]=torch.einsum('abij,bc->acij',a[i-1],u[:,:k]*s[:k])
    return _MPO(tuple(a)),math.sqrt(err2)

@torch.no_grad()
def square_mpo(w,*,max_elements=2_000_000):
    out=[]
    for a in w.cores:
        l,r,d,e=a.shape
        if l*l*r*r*d*e>max_elements:raise ValueError('factor square workspace cap exceeded')
        out.append(torch.einsum('abpq,cdqs->acbdps',a,a).reshape(l*l,r*r,d,e))
    out[0]*=.5;return _MPO(tuple(out))

@dataclass(frozen=True)
class FactorHamiltonian:
    density:DensityFactors
    rounding_tol:float=1e-12
    max_rank:int|None=None
    max_elements:int=2_000_000
    allow_unconverged:bool=False
    max_total_elements:int=10_000_000
    def components(self):
        for w,_ in self.component_records():yield w
    def component_records(self):
        """Yield effective one-body + density squares as independent MPOs.

        Sum is streamed when building; cached solver may retain all components.
        Constant included as an identity factor. No global summed MPO formed.
        """
        if not self.density.converged and not self.allow_unconverged:raise ValueError('unconverged integral factorization')
        h=self.density.h.clone();n=len(h)
        for L in self.density.factors:h-=.5*L@L
        w,e=round_mpo(one_body_channels(h),self.rounding_tol,self.max_rank);yield w,dict(kind="one_body",rounding_error=e,operator_error_bound=e)
        for L in self.density.factors:
            rho,e=round_mpo(one_body_channels(L),self.rounding_tol,self.max_rank)
            w,f=round_mpo(square_mpo(rho,max_elements=self.max_elements),self.rounding_tol,self.max_rank)
            b=2*float(torch.linalg.eigvalsh(L).abs().sum());yield w,dict(kind="density_square",rounding_error=f,density_error=e,operator_error_bound=f+e*(2*b+e)/2)
        if self.density.constant:
            a=[torch.eye(4,dtype=D)[None,None] for _ in range(n)];a[0]=a[0]*self.density.constant;yield _MPO(tuple(a)),dict(kind="constant",rounding_error=0.,operator_error_bound=0.)

    def build(self):
        """Return bounded component list and conservative error diagnostics.

        Integral residual bound assumes exact PSD residual and valid columns.
        Roundoff is not included; rounding bounds use Frobenius tail norms.
        """
        if self.max_total_elements<1:raise ValueError('invalid total workspace cap')
        parts=[];records=[];numel=0
        for w,r in self.component_records():
            numel+=sum(a.numel() for a in w.cores)
            if numel>self.max_total_elements:raise ValueError('factor MPO total storage cap exceeded')
            parts.append(w);records.append(r)
        return tuple(parts),dict(elements=numel,components=len(parts),records=records,
            integral_operator_bound=2*len(self.density.h)**4*self.density.residual_diagonal_max,
            mpo_operator_bound=sum(r['operator_error_bound'] for r in records))

@dataclass(frozen=True)
class FrozenHamiltonian:
    """Built component MPOs; reuse immutable numerical data across charts."""
    parts:tuple
    diagnostics:dict
    def components(self):return iter(self.parts)
    def build(self):return self.parts,self.diagnostics

def freeze_hamiltonian(hamiltonian):
    return FrozenHamiltonian(*hamiltonian.build()) if isinstance(hamiltonian,FactorHamiltonian) else hamiltonian


def symmetric_pair_templates(n):
    """Unnormalized symmetric pair density templates in packed ERI order."""
    out=[]
    for i in range(n):
        for j in range(i+1):
            A=torch.zeros(n,n,dtype=D);A[i,j]=A[j,i]=1.
            out.append(A)
    return tuple(out)

def multiply_mpo(a,b,*,max_elements=2000000):
    """Exact local MPO product, no rank truncation."""
    out=[]
    for u,v in zip(a.cores,b.cores):
        l,r,d,e=u.shape;L,R,_,_=v.shape
        if l*L*r*R*d*e>max_elements:raise ValueError("exact pair MPO workspace exceeded")
        out.append(torch.einsum("abpq,cdqs->acbdps",u,v).reshape(l*L,r*R,d,e))
    return _MPO(tuple(out))

def _scale_mpo(a,w):
    return _MPO((a.cores[0]*w,*a.cores[1:]))

def exact_pair_records(n,*,max_pairs=21,max_elements=2000000):
    """Yield unweighted pair contributions to exact spin-free H2.
    For a>b use (D_a D_b + D_b D_a - D_(A_a A_b+A_b A_a))/2.
    For a=b use (D_a^2 - D_(A_a^2))/2.
    Packed chemists' ERI coefficient multiplies each record.
    """
    A=symmetric_pair_templates(n)
    if len(A)>max_pairs:raise ValueError("exact pair reference budget exceeded")
    Dm=tuple(one_body_channels(v) for v in A)
    for a in range(len(A)):
        for b in range(a+1):
            x,y=A[a],A[b]
            pieces=[_scale_mpo(multiply_mpo(Dm[a],Dm[b],max_elements=max_elements),.5)]
            if a!=b:pieces.append(_scale_mpo(multiply_mpo(Dm[b],Dm[a],max_elements=max_elements),.5))
            correction=x@y if a==b else x@y+y@x
            if torch.any(correction):pieces.append(_scale_mpo(one_body_channels(correction),-.5))
            yield a,b,tuple(pieces)

@torch.no_grad()
def exact_pair_components(source,*,max_pairs=21,max_elements=2000000,max_total_elements=10000000):
    """Bounded exact Hamiltonian, linear in every packed ERI coefficient.
    No factorization or rounding changes the scalar energy used for forces.
    """
    n=source.n;p=n*(n+1)//2
    if p>max_pairs:raise ValueError("exact pair reference budget exceeded")
    G=torch.stack([torch.as_tensor(source.column(i),dtype=D) for i in range(p)],dim=1)
    if G.shape!=(p,p) or not torch.isfinite(G).all() or not torch.allclose(G,G.T,rtol=0,atol=1e-10):raise ValueError("invalid symmetric ERI pair matrix")
    out=[];count=0
    def add(op):
        nonlocal count
        count+=sum(t.numel() for t in op.cores)
        if count>max_total_elements:raise ValueError("exact pair total storage cap exceeded")
        out.append(op)
    add(one_body_channels(source.h))
    if source.constant:
        v=[torch.eye(4,dtype=D)[None,None] for _ in range(n)];v[0]=v[0]*source.constant;add(_MPO(tuple(v)))
    for a,b,ops in exact_pair_records(n,max_pairs=max_pairs,max_elements=max_elements):
        if G[a,b]!=0:
            for op in ops:add(_scale_mpo(op,G[a,b]))
    return tuple(out),dict(elements=count,components=len(out),integral_operator_bound=0.,mpo_operator_bound=0.)
