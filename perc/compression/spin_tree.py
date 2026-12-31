"""Reference SU(2) x U(1) spin-adapted binary tree tensors.

Reduced intertwiners are variational; magnetic CG coefficients are fixed.
Dense reference/audit only (explicit limit). Fermionic spatial orbitals use
occupation basis |0>, |down>, |up>, |up down> and graded block permutations.
Spin-only sites are distinguishable. No general loopy network optimizer.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product, combinations
import math
import torch
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

D=torch.float64

@dataclass(frozen=True)
class Site:
    irreps: tuple  # (integer particle number, twice spin), each occurrence = one multiplet
    fermion: bool=False
    def __post_init__(self):
        if not self.irreps or any(not isinstance(q,int) or not isinstance(j,int) or j<0 for q,j in self.irreps):raise ValueError('invalid local irreps')
    @property
    def dim(self):return sum(j+1 for _,j in self.irreps)
    @property
    def charges(self):return tuple(q for q,j in self.irreps for _ in range(j+1))

def spin_site(twice_spin=1):return Site(((0,twice_spin),))
def orbital_site():return Site(((0,0),(1,1),(2,0)),True)

def leaves(t):return (t,) if isinstance(t,int) else leaves(t[0])+leaves(t[1])
def balanced(ids):
    ids=tuple(ids)
    if len(ids)==1:return ids[0]
    m=len(ids)//2;return balanced(ids[:m]),balanced(ids[m:])
def chain(ids):
    ids=tuple(ids);t=ids[0]
    for i in ids[1:]:t=(t,i)
    return t

def trees(positions,correlation=None,cells=(),seeds=4):
    """Agglomerative geometric/correlation/hyperedge trees plus chain and balanced.
    Distances and affinities independently normalized. No unrestricted graph claim.
    """
    x=torch.as_tensor(positions,dtype=D);n=len(x)
    if x.ndim!=2 or n<2 or not torch.isfinite(x).all():raise ValueError('invalid positions')
    d=torch.cdist(x,x);d=d/max(float(d.max()),1e-15)
    c=torch.zeros_like(d) if correlation is None else torch.as_tensor(correlation,dtype=D)
    if c.shape!=d.shape or not torch.isfinite(c).all() or (c<0).any() or not torch.allclose(c,c.T):raise ValueError('invalid correlation')
    c=c/max(float(c.max()),1e-15);h=torch.zeros_like(d)
    for cell in cells:
        ids=tuple(cell)
        if len(ids)<2 or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=n:raise ValueError('invalid hyperedge')
        for i,j in combinations(ids,2):h[i,j]+=1/(len(ids)-1);h[j,i]=h[i,j]
    h=h/max(float(h.max()),1e-15)
    out={chain(range(n)),balanced(range(n))}
    for w in ((1,0,0),(0,1,0),(0,0,1),(1,1,1),(.25,1,1),(1,.25,.25)):
        clusters=list(range(n));m=w[0]*d-w[1]*c-w[2]*h
        while len(clusters)>1:
            i,j=min(combinations(range(len(clusters)),2),key=lambda p:(float(m[list(leaves(clusters[p[0]]))][:,list(leaves(clusters[p[1]]))].mean()),p))
            t=(clusters[i],clusters[j]);clusters=[a for k,a in enumerate(clusters) if k not in (i,j)]+[t]
        out.add(clusters[0])
    gen=torch.Generator().manual_seed(7)
    for _ in range(seeds):out.add(balanced(torch.randperm(n,generator=gen).tolist()))
    return tuple(sorted(out,key=repr))

@lru_cache(None)
def cg(a,b,c):
    """CG coefficients, all spins represented as twice their value."""
    out=torch.zeros(a+1,b+1,c+1,dtype=D)
    for i,j in product(range(a+1),range(b+1)):
        ma=-a+2*i;mb=-b+2*j;m=ma+mb
        if abs(m)<=c and (m+c)%2==0:
            out[i,j,(m+c)//2]=float(clebsch_gordan(Rational(a,2),Rational(b,2),Rational(c,2),Rational(ma,2),Rational(mb,2),Rational(m,2)))
    return out

def _basis_leaf(site,dtype):
    basis={};off=0
    for q,j in site.irreps:
        b=torch.eye(site.dim,dtype=dtype)[:,off:off+j+1][:,None,:];off+=j+1
        key=q,j;basis[key]=torch.cat((basis[key],b),1) if key in basis else b
    return basis

def _fuse(a,b,only=None):
    out={};labels={}
    for (qa,ja),A in a.items():
      for (qb,jb),B in b.items():
        for j in range(abs(ja-jb),ja+jb+1,2):
            key=qa+qb,j
            if only is not None and key not in only:continue
            g=cg(ja,jb,j).to(A)
            C=torch.einsum('iam,jbn,mnk->ijabk',A,B,g).reshape(A.shape[0]*B.shape[0],A.shape[1]*B.shape[1],j+1)
            out.setdefault(key,[]).append(C);labels.setdefault(key,[]).append(((qa,ja),(qb,jb),A.shape[1],B.shape[1]))
    return {k:torch.cat(v,1) for k,v in out.items()},labels

def _permutation(sites,order):
    dims=[s.dim for s in sites];n=math.prod(dims)
    ids=torch.arange(n).reshape(dims).permute(*order).reshape(-1)
    # Sign for swapping fermionic blocks with odd occupancies.
    sign=torch.ones(dims,dtype=D);pos={s:i for i,s in enumerate(order)}
    for i,j in combinations(range(len(sites)),2):
        if sites[i].fermion and sites[j].fermion and pos[i]>pos[j]:
            sh=[1]*len(sites);sh[i]=dims[i];a=torch.tensor(sites[i].charges).reshape(sh)
            sh=[1]*len(sites);sh[j]=dims[j];b=torch.tensor(sites[j].charges).reshape(sh)
            sign*=1-2*((a*b)%2)
    return ids,sign.permute(*order).reshape(-1)

@dataclass(frozen=True)
class SectorOperator:
    indices: object
    matrix: object

def expect(y,o):
    if isinstance(o,SectorOperator):
        y=y[torch.as_tensor(o.indices,dtype=torch.long,device=y.device)];o=o.matrix
    return torch.vdot(y,torch.as_tensor(o).to(y)@y)

def mean_width(x):
    if len(x)==2:return float((x[0]-x[1]).norm())
    x=x-x.mean(0)
    if int(torch.linalg.matrix_rank(x))<=1:return float(torch.cdist(x,x).max())
    g=torch.randn(1024,x.shape[1],dtype=D,generator=torch.Generator().manual_seed(0));z=g@x.T
    return float(math.sqrt(math.pi/2)*(z.max(1).values-z.min(1).values).mean())

@dataclass
class Node:
    tree: object
    maps: dict
    labels: dict
    left: object=None
    right: object=None
    leaf: dict=None

class SpinTree:
    """Exact spin intertwiners; only reduced maps and root vector are learned."""
    def __init__(self,sites,tree,reference,target=(0,0,0),cap=1,max_dim=4096):
        self.sites=tuple(sites);self.tree=tree;self.order=leaves(tree);self.target=tuple(target);self.cap=cap
        n=len(sites);dims=[s.dim for s in sites];self.dim=math.prod(dims)
        if sorted(self.order)!=list(range(n)) or n<2 or self.dim>max_dim or cap<1:raise ValueError('invalid tree or dense audit cap')
        q,j,m=target
        if j<0 or abs(m)>j or (m+j)%2:raise ValueError('invalid target spin')
        ref=torch.as_tensor(reference).reshape(-1);ref=ref.to(torch.complex128 if ref.is_complex() else D)
        if ref.numel()!=self.dim or not torch.isfinite(ref).all() or ref.norm()==0:raise ValueError('invalid reference')
        self.ref=ref/ref.norm();self.ids,self.sign=_permutation(sites,self.order);self.ordered=(self.ref[self.ids]*self.sign).reshape([dims[i] for i in self.order]);self.params=[]
        def build(t,root=False):
            if isinstance(t,int):
                b=_basis_leaf(sites[t],self.ref.dtype);return Node(t,{}, {},leaf=b),b
            l,A=build(t[0]);r,B=build(t[1]);F,labels=_fuse(A,B,{(q,j)} if root else None);maps={};out={}
            if root:
                key=q,j
                if key not in F:raise ValueError('target irrep unavailable at cap')
                basis=F[key][:,:,(m+j)//2];v=basis.mH@self.ordered.flatten()
                if v.norm()<1e-14:raise ValueError('reference has no overlap in retained target sector')
                v=torch.nn.Parameter(v[:,None]);maps[key]=v;self.params.append(v);out[key]=torch.einsum('dim,ik->dkm',F[key],v)
            else:
                local=leaves(t);start=self.order.index(local[0]);axes=tuple(range(start,start+len(local)));rest=tuple(i for i in range(n) if i not in axes)
                M=self.ordered.permute(*axes,*rest).reshape(next(iter(F.values())).shape[0],-1)
                for key,basis in F.items():
                    proj=torch.einsum('dim,de->ime',basis.conj(),M);rho=torch.einsum('ime,jme->ij',proj,proj.conj())
                    ev,U=torch.linalg.eigh(rho);keep=min(cap,int((ev>1e-24).sum()))
                    if not keep:continue
                    v=torch.nn.Parameter(U[:,-keep:].contiguous());maps[key]=v;self.params.append(v);out[key]=torch.einsum('dim,ik->dkm',basis,v)
            return Node(t,maps,labels,l,r),out
        self.root,_=build(tree,True)
    def _basis(self,node):
        if node.leaf is not None:return node.leaf
        F,_=_fuse(self._basis(node.left),self._basis(node.right),set(node.maps))
        return {k:torch.einsum('dim,ik->dkm',F[k],v) for k,v in node.maps.items()}
    def state(self):
        q,j,m=self.target;y=self._basis(self.root)[q,j][:,0,(m+j)//2];z=torch.zeros_like(y);z[self.ids]=y*self.sign
        norm=z.norm()
        if not torch.isfinite(norm) or norm<=1e-30:raise ValueError('zero or nonfinite tree state')
        return z/norm
    def audit(self,operators):
        y=self.state();return {k:expect(y,o) for k,o in operators.items()}
    def fit(self,operators,targets,tolerances,steps=50):
        """Fixed CG structure; optimize reduced intertwiners, then independently audit."""
        O=operators;best=None
        def check():
            nonlocal best
            vals=self.audit(O);err={k:float((v-targets[k]).abs().detach()) for k,v in vals.items()};score=max(err[k]/max(tolerances[k],1e-14) for k in err)
            if best is None or score<best[0]:best=(score,[v.detach().clone() for v in self.params],err)
            return score<=1
        if not check() and steps:
            opt=torch.optim.LBFGS(self.params,lr=.7,max_iter=steps,line_search_fn='strong_wolfe',tolerance_grad=1e-13,tolerance_change=1e-15)
            def closure():
                opt.zero_grad();vals=self.audit(O);loss=sum(((v-targets[k]).abs()/max(abs(targets[k]),.1)).square() for k,v in vals.items());loss.backward();return loss
            opt.step(closure);check()
        with torch.no_grad():
            for p,v in zip(self.params,best[1]):p.copy_(v)
        return best[2],best[0]<=1
    @torch.no_grad()
    def compile_product(self):
        """Expand local CG intertwiners only, not the global state. For parity-even local
        product observables this works also on graded reordered fermionic sites."""
        def identity_blocks(shapes):
            d=sum(m*(j+1) for (_,j),m in shapes.items());I=torch.eye(d,dtype=self.ref.dtype);b={};off=0
            for k,m in shapes.items():
                r=m*(k[1]+1);b[k]=I[:,off:off+r].reshape(d,m,k[1]+1);off+=r
            return b
        def visit(node,root=False):
            if node.leaf is not None:
                b=torch.cat([v.reshape(v.shape[0],-1) for v in node.leaf.values()],1)
                return (node.tree,b),{k:v.shape[1] for k,v in node.leaf.items()}
            l,L=visit(node.left);r,R=visit(node.right);A=identity_blocks(L);B=identity_blocks(R);F,_=_fuse(A,B,set(node.maps))
            dl=next(iter(A.values())).shape[0];dr=next(iter(B.values())).shape[0]
            b={k:torch.einsum('dim,ik->dkm',F[k],v) for k,v in node.maps.items()}
            if root:
                q,j,m=self.target;C=b[q,j][:,0,(m+j)//2].reshape(dl,dr,1)
            else:C=torch.cat([v.reshape(dl*dr,-1) for v in b.values()],1).reshape(dl,dr,-1)
            return (l,r,C),{k:v.shape[1] for k,v in node.maps.items()}
        return visit(self.root,True)[0]
    def product_expectation(self,compiled,operators):
        if len(operators)!=len(self.sites):raise ValueError('one local operator per site')
        ops=[]
        for s,o in zip(self.sites,operators):
            o=torch.as_tensor(o).to(self.ref)
            if o.shape!=(s.dim,s.dim):raise ValueError('operator shape')
            if s.fermion:
                p=torch.tensor(s.charges)%2
                if (o[(p[:,None]!=p[None,:])].abs()>1e-14).any():raise ValueError('parity-odd local operator unsupported')
            ops.append(o)
        def rec(t,identity=False):
            if len(t)==2:
                i,b=t;return b.mH@b if identity else b.mH@ops[i]@b
            l,r,C=t;A=rec(l,identity);B=rec(r,identity)
            return torch.einsum('ab,cd,ace,bdf->ef',A,B,C.conj(),C)
        return (rec(compiled)/rec(compiled,True)).squeeze()
    @property
    def reduced_parameters(self):return sum(x.numel() for x in self.params)
    def resources(self,positions,cells=(),correlation=None):
        x=torch.as_tensor(positions,dtype=D);corr=torch.zeros(len(x),len(x),dtype=D) if correlation is None else torch.as_tensor(correlation,dtype=D)
        geo=top=cor=0.;expanded=0;rank=1
        def visit(node,parent=None):
            nonlocal geo,top,cor,expanded,rank
            ids=leaves(node.tree);center=x[list(ids)].mean(0)
            if node.leaf is not None:return sum(b.shape[1]*b.shape[2] for b in node.leaf.values())
            l=visit(node.left,center);r=visit(node.right,center);d=sum(v.shape[1]*(k[1]+1) for k,v in node.maps.items());d=1 if parent is None else d
            expanded+=l*r*d;rank=max(rank,d)
            if parent is not None:
                log=math.log2(d);geo+=float((center-parent).norm())*log;inside=set(ids);outside=set(range(len(x)))-inside
                top+=sum(mean_width(x[list(c)]) for c in cells if inside.intersection(c) and outside.intersection(c))*log
                cor+=float(corr[list(inside)][:,list(outside)].sum())*log
            return d
        visit(self.root)
        return dict(reduced_parameters=self.reduced_parameters,expanded_parameters=expanded,max_magnetic_rank=rank,geometry=geo,topology=top,correlation=cor)

def search(sites,reference,operators,tolerances,positions,*,target=(0,0,0),caps=(1,2),cells=(),correlation=None,steps=0,weights=(1.,.1,.1,.1),max_dim=4096):
    ref=torch.as_tensor(reference).flatten();ref=ref/ref.norm();targets={k:expect(ref,o).item() for k,o in operators.items()};rows=[];best=None
    for t in trees(positions,correlation,cells):
        for cap in caps:
            try:model=SpinTree(sites,t,ref,target,cap,max_dim)
            except ValueError as e:
                if str(e).startswith(('target irrep','reference has')):continue
                raise
            errors,ok=model.fit(operators,targets,tolerances,steps);c=model.resources(positions,cells,correlation);score=sum(w*c[k] for w,k in zip(weights,('reduced_parameters','geometry','topology','correlation')));rows.append(dict(tree=repr(t),cap=cap,errors=errors,feasible=ok,objective=score,**c))
            if ok and (best is None or score<best[0]):best=(score,model,rows[-1])
    if best is None:raise ValueError('no feasible spin tree')
    return best[1],best[2],rows
