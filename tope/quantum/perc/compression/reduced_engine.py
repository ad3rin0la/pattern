"""Reduced Wigner environments and matrix-free tree updates for PERC.
Real CPU reference kernels. No global state; operator components Q retained,
not magnetic state indices. Generalized norm whitening is still dense local.
"""
from functools import lru_cache
from itertools import product
import math
import copy
import torch
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
from sympy import Rational
from sympy.physics.wigner import wigner_6j,wigner_9j
from .spin_tree import cg,leaves
from .su2_dmrg import SU2TreeDMRG,_prepare,_MPO,_slices,_fusions,D

@lru_cache(None)
def recouple6(a,b,c,J,x,y):
    """Overlap <a(bc)y;J|((ab)x c);J> in twice-spin convention."""
    try:
        z=wigner_6j(*[Rational(v,2) for v in (a,b,x,c,J,y)])
        return (-1)**((a+b+c+J)//2)*math.sqrt((x+1)*(y+1))*float(z)
    except ValueError:return 0.

@lru_cache(None)
def recouple9(a,k,A,b,l,B,c,m,C):
    """Overlap of the two four-angular-momentum coupling schemes."""
    try:return math.sqrt((A+1)*(B+1)*(c+1)*(m+1))*float(wigner_9j(*[Rational(v,2) for v in (a,k,A,b,l,B,c,m,C)]))
    except ValueError:return 0.

@lru_cache(None)
def operator_basis(a,b,k):
    # Matrix <a ma|T^k_q|b mb> = CG(b mb,k q;a ma)*reduced.
    return cg(b,k,a).permute(2,0,1).contiguous()

def decompose_operator(op,bra,ket=None):
    """Batch magnetic local matrices -> irreducible reduced Q components."""
    ket=bra if ket is None else ket;bs,_=_slices(bra);ks,_=_slices(ket);out={}
    for A,ma in bra.items():
        for a,mb in ket.items():
            x=op[:,bs[A],ks[a]].reshape(len(op),ma,A[1]+1,mb,a[1]+1)
            for k in range(abs(A[1]-a[1]),A[1]+a[1]+1,2):
                g=operator_basis(A[1],a[1],k)
                v=torch.einsum('tixjy,xyq->tijq',x,g)*(k+1)/(A[1]+1)
                if v.detach().abs().max()>1e-15:out[A,a,k]=v
    return out

def fuse_reduced(left,right,blocks,*,mpo=False):
    """Reduced operator environment contraction; no magnetic state arrays.
    Operator tensor ranks/components are retained for nonscalar product terms.
    """
    out={}
    for (A,a,k),L in left.items():
        for (B,b,l),R in right.items():
            for (Ab,Bb,C),U in blocks.items():
                if (Ab,Bb)!=(A,B):continue
                for (ak,bk,c),V in blocks.items():
                    if (ak,bk)!=(a,b):continue
                    for m in range(abs(k-l),k+l+1,2):
                        if not abs(c[1]-m)<=C[1]<=c[1]+m or (c[1]+m+C[1])%2:continue
                        f=recouple9(a[1],k,A[1],b[1],l,B[1],c[1],m,C[1])
                        if abs(f)<1e-15:continue
                        v=f*(torch.einsum('ltijq,truvs,iux,jvy,qsk->lrxyk',L,R,U,V,cg(k,l,m)) if mpo else torch.einsum('tijq,tuvr,iux,jvy,qrs->txys',L,R,U,V,cg(k,l,m)))
                        key=C,c,m;out[key]=out.get(key,0)+v
    return out

def reduced_values(model,ops):
    """Expectations before normalization for a batch of product operators."""
    def visit(n):
        if n.leaf is not None:
            x=torch.einsum('pa,tpq,qb->tab',n.leaf,ops[n.tree],n.leaf)
            return decompose_operator(x,n.sectors)
        return fuse_reduced(visit(n.left),visit(n.right),n.blocks)
    q,j,m=model.target;key=(q,j);idx=(m+j)//2
    out=torch.zeros(len(ops[0]),dtype=D)
    for (A,a,k),v in visit(model.root).items():
        if A==a==key and k%2==0:out=out+v[:,0,0,k//2]*operator_basis(j,j,k)[idx,idx,k//2]
    return out

def reduced_mpo_value(model,prepared):
    """Irreducible environments with two open MPO virtual legs per subtree."""
    def visit(n):
        if n.leaf is not None:
            w=prepared.cores[n.tree];x=torch.einsum('pa,ltpq,qb->ltab',n.leaf,w,n.leaf)
            z=decompose_operator(x.flatten(0,1),n.sectors)
            return {k:v.reshape(w.shape[0],w.shape[1],*v.shape[1:]) for k,v in z.items()}
        return fuse_reduced(visit(n.left),visit(n.right),n.blocks,mpo=True)
    q,j,m=model.target;key=q,j;idx=(m+j)//2;out=torch.zeros((),dtype=D)
    for (A,a,k),v in visit(model.root).items():
        if A==a==key and k%2==0:out=out+v[0,0,0,0,k//2]*operator_basis(j,j,k)[idx,idx,k//2]
    return out


def reduced_expectation(model,terms):
    prepared=model.prepare(terms) if hasattr(model,'prepare') else _prepare(terms,model.sites,model.order)
    val=reduced_mpo_value(model,prepared) if isinstance(prepared,_MPO) else sum(torch.dot(v,reduced_values(model,z)) for v,z in model._chunks(prepared))
    norm=reduced_values(model,model.identity[1])[0]
    if norm<=1e-28:raise ValueError('zero norm')
    return val/norm

class MatrixFreeSU2(SU2TreeDMRG):
    """Matrix-free reduced-coordinate Ritz solve; local norm still dense.
    Backend magnetic uses cached local environments, reduced uses Wigner
    contractions + quadratic differentiation (slow reference path).
    """
    def __init__(self,*args,backend='magnetic',native_gram=None,**kwargs):
        super().__init__(*args,**kwargs)
        if backend not in ('magnetic','reduced'):raise ValueError('unknown backend')
        self.backend=backend;self.native_gram=native_gram;self.matvecs=0;self.max_whitened_dimension=0

    def prepare(self,op):return _prepare(op,self.sites,self.order)

    @torch.no_grad()
    def canonicalize(self):
        for n in self.nodes[:-1]:
            for k,m in list(n.sectors.items()):
                blocks=[v for key,v in n.blocks.items() if key[2]==k]
                g=self.native_gram(blocks,m) if self.native_gram is not None else sum((v.reshape(-1,m).T@v.reshape(-1,m) for v in blocks),torch.zeros(m,m,dtype=D))
                ev,U=torch.linalg.eigh((g+g.T)/2);keep=ev>max(1e-28,float(ev[-1])*1e-13)
                if not keep.any():keep[-1]=True
                e=ev[keep].clamp_min(1e-28);V=U[:,keep];self._change(n,k,V/e.sqrt(),e.sqrt()[:,None]*V.T)
        return self

    def _action(self,n,prepared,cores,B):
        p=B.shape[-1];flat=B.reshape(-1,p)
        if isinstance(prepared,_MPO):
            L,R,E=self._mpo_env(prepared.cores,cores,n)
            def action(v):
                t=(flat@v).reshape(B.shape[:-1]);y=torch.einsum('xyab,yzcd,xzef,bdf->ace',L,R,E,t)
                return flat.T@y.flatten()
        else:
            dl,dr,do=B.shape[:-1];count=len(prepared[0])*(dl*dl+dr*dr+do*do)
            env=[(c,*self._env(w,cores,n)) for c,w in self._chunks(prepared)] if count<=self.local_elements else None
            def action(v):
                t=(flat@v).reshape(B.shape[:-1]);y=torch.zeros_like(t)
                for c,L,R,E in (env if env is not None else ((c,*self._env(w,cores,n)) for c,w in self._chunks(prepared))):y+=torch.einsum('tab,tcd,tef,bdf,t->ace',L,R,E,t,c)
                return flat.T@y.flatten()
        return action

    def _reduced_action(self,n,prepared):
        original=n.blocks;shapes=[(k,a.shape,a.numel()) for k,a in original.items()]
        def action(v):
            with torch.enable_grad():
                v=v.detach().requires_grad_(True);off=0;blocks={}
                for k,s,p in shapes:blocks[k]=v[off:off+p].reshape(s);off+=p
                n.blocks=blocks
                try:
                    val=reduced_mpo_value(self,prepared) if isinstance(prepared,_MPO) else sum(torch.dot(c,reduced_values(self,w)) for c,w in self._chunks(prepared))
                    return torch.autograd.grad(val,v)[0].detach()/2 if val.requires_grad else torch.zeros_like(v)
                finally:n.blocks=original
        return action

    @torch.no_grad()
    def optimize_node(self,n,H,tol=1e-10):
        p=sum(a.numel() for a in n.blocks.values())
        if p>self.local_limit:raise ValueError('local reduced dimension exceeds configured cap')
        if self.backend=='magnetic':
            cores={id(k):self._core(k) for k in self.nodes};B=self._core(n,True)
            N=self._matrix(n,self.identity,cores,B);action=self._action(n,H,cores,B)
            self.max_magnetic_dimension=max(self.max_magnetic_dimension,B.numel()//p)
        else:
            na=self._reduced_action(n,self.identity);N=torch.stack([na(v) for v in torch.eye(p,dtype=D)],1);action=self._reduced_action(n,H)
        ev,U=torch.linalg.eigh((N+N.T)/2);keep=ev>max(1e-16,float(ev[-1])*1e-12)
        if not keep.any():raise ValueError('singular local norm')
        Q=U[:,keep]/ev[keep].sqrt();d=Q.shape[1]
        def mv(v):
            self.matvecs+=1
            return (Q.T@action(Q@torch.as_tensor(v,dtype=D))).numpy()
        if d<=2:
            a=np.column_stack([mv(v) for v in np.eye(d)]);_,V=np.linalg.eigh((a+a.T)/2);u=V[:,0]
        else:
            _,V=eigsh(LinearOperator((d,d),matvec=mv,dtype=np.float64),k=1,which='SA',tol=tol,v0=np.linspace(1,2,d));u=V[:,0]
        v=Q@torch.from_numpy(u);off=0
        for k,t in n.blocks.items():n.blocks[k]=v[off:off+t.numel()].reshape(t.shape).clone();off+=t.numel()
        self.local_solves+=1;self.max_local_dimension=max(self.max_local_dimension,p);self.max_whitened_dimension=max(self.max_whitened_dimension,d)

    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9):
        H=_prepare(hamiltonian,self.sites,self.order);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):self.optimize_node(n,H,tolerance/10)
            e=float(reduced_expectation(self,hamiltonian)) if self.backend=='reduced' else self.expectation_prepared(H)
            self.history.append(e)
            if len(self.history)>1 and abs(self.history[-1]-self.history[-2])<=tolerance:self.converged=True;break
        return self.history[-1]

    @torch.no_grad()
    def expand_edge(self,child):
        """Exact two-node fusion: make child an identity fusion map and absorb
        its old reduced tensors in the parent. Discovers all allowed irreps.
        """
        if child.parent is None or child.leaf is not None:raise ValueError('internal nonroot edge required')
        parent=child.parent;side=0 if parent.left is child else 1
        old=child.blocks;d={};layout=[]
        for a,b,k,ma,mb in _fusions(child.left.sectors,child.right.sectors):
            off=d.get(k,0);d[k]=off+ma*mb;layout.append((a,b,k,ma,mb,off))
        # Only irreps coupling to an existing parent output are useful.
        L=d if side==0 else parent.left.sectors;R=d if side==1 else parent.right.sectors
        allowed=[(a,b,k,ma,mb) for a,b,k,ma,mb in _fusions(L,R) if k in parent.sectors]
        active={z[side] for z in allowed};d={k:m for k,m in d.items() if k in active}
        if sum(ma*mb*parent.sectors[k] for a,b,k,ma,mb in allowed)>self.local_limit or sum(ma*mb*d[k] for a,b,k,ma,mb,_ in layout if k in d)>self.local_elements:raise ValueError("two-node expansion exceeds configured cap")
        child.blocks={};maps={}
        for a,b,k,ma,mb,off in layout:
            if k not in d:continue
            t=torch.zeros(ma*mb,d[k],dtype=D);t[:,off:off+ma*mb]=torch.eye(ma*mb,dtype=D);child.blocks[a,b,k]=t.reshape(ma,mb,-1)
            if (a,b,k) in old:
                v=old[a,b,k].reshape(ma*mb,-1)
                if k not in maps:maps[k]=torch.zeros(d[k],v.shape[1],dtype=D)
                maps[k][off:off+ma*mb]=v
        new={}
        for a,b,k,ma,mb in allowed:
            v=parent.blocks.get((a,b,k));ch=(a,b)[side]
            if v is None:new[a,b,k]=torch.zeros(ma,mb,parent.sectors[k],dtype=D)
            elif side==0:new[a,b,k]=torch.einsum('ia,abc->ibc',maps[ch],v)
            else:new[a,b,k]=torch.einsum('jb,abc->ajc',maps[ch],v)
        child.sectors=d;parent.blocks=new
        return parent

    def two_node_step(self,child,hamiltonian,cap,*,observables=None,tolerances=None,energy_tol=1e-7):
        """Expand a fusion edge, optimize combined two-node tensor, then audit
        truncation against the untruncated local Ritz state. Return both if
        compression fails. Never modifies the input model.
        """
        out=copy.deepcopy(self);ch=next(n for n in out.nodes if n.tree==child)
        p=out.expand_edge(ch);out.optimize_node(p,out.prepare(hamiltonian));out.canonicalize()
        compressed,report=observable_truncate(out,hamiltonian,cap,observables=observables,tolerances=tolerances,energy_tol=energy_tol,bond_caps={child:cap},only_bond=child)
        return (compressed if report['accepted'] else out),report


def observable_truncate(model,hamiltonian,cap,*,observables=None,tolerances=None,energy_tol=1e-7,bond_caps=None,only_bond=None,importance=1.):
    """Density targeting by norm + operator-inserted environment magnitudes.
    PSD metric uses the absolute symmetric normalized-expectation gradient
    of a bond projector, not a response-state RDM; hard final audit.
    """
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if set(obs)!=set(tol) or min([energy_tol,*tol.values(),importance])<0 or cap<1:raise ValueError('invalid observable controls')
    ref={'energy':model.expectation(hamiltonian),**{k:model.expectation(o) for k,o in obs.items()}}
    out=copy.deepcopy(model);out.canonicalize();bond_caps={} if bond_caps is None else bond_caps
    for n in out.nodes[:-1]:
        if only_bond is not None and n.tree!=only_bond:continue
        limit=bond_caps.get(n.tree,cap)
        if max(n.sectors.values())<=limit:continue
        out.canonicalize();cores={id(k):out._core(k) for k in out.nodes};_,_,E=out._env(out.identity[1],cores,n);E=E[0];s,_=_slices(n.sectors)
        # Full insertion on both sides of the projected bond. At P=I,
        # d Tr(A P E^T P^T)/dP = A E^T + A^T E (index convention below).
        envs=[];C=cores[id(n)];norm=out._norm(cores)
        for name,op in obs.items():
            prep=out.prepare(op) if hasattr(out,"prepare") else _prepare(op,out.sites,out.order)
            total=torch.zeros_like(E)
            if isinstance(prep,_MPO):
                L,R,V=out._mpo_env(prep.cores,cores,n)
                A=torch.einsum('xyab,yzcd,ace,bdf->xzef',L,R,C,C)
                total=torch.einsum('xzik,xzjk->ij',A,V)+torch.einsum('xzki,xzkj->ij',A,V)
            else:
                for coeff,w in out._chunks(prep):
                    L,R,V=out._env(w,cores,n)
                    A=torch.einsum('tab,tcd,ace,bdf->tef',L,R,C,C)
                    total+=torch.einsum('t,tik,tjk->ij',coeff,A,V)+torch.einsum('t,tki,tkj->ij',coeff,A,V)
            envs.append(((total-2*ref[name]*E)/norm,max(tol[name],1e-12)))
        for k,sl in s.items():
            m=n.sectors[k];d=k[1]+1
            if m<=limit:continue
            def red(v):return torch.einsum('aibi->ab',v[sl,sl].reshape(m,d,m,d))
            g=red(E);g=(g+g.T)/2;scale=max(float(g.trace()),1e-30)
            for v,t in envs:
                h=red(v);ev,U=torch.linalg.eigh((h+h.T)/2);a=(U*ev.abs())@U.T
                g+=importance*scale*a/max(float(a.trace()),t,1e-30)
            _,U=torch.linalg.eigh(g);V=U[:,-limit:];out._change(n,k,V,V.T)
    val={'energy':out.expectation(hamiltonian),**{k:out.expectation(o) for k,o in obs.items()}};err={k:abs(v-ref[k]) for k,v in val.items()}
    accepted=err['energy']<=energy_tol+1e-12 and all(err[k]<=tol[k]+1e-12 for k in obs)
    return out,dict(accepted=accepted,errors=err,reference=ref,values=val)

@torch.no_grad()
def rotate_right(model,tree):
    """Exact local ((A,B),C) -> (A,(B,C)) rotation via 6j recoupling.
    Retains all new fusion channels initially; canonicalize/truncate afterwards.
    Leaf order unchanged (no fermionic swaps). Returns an independent model.
    """
    from .su2_dmrg import _Node
    out=copy.deepcopy(model);p=next(n for n in out.nodes if n.tree==tree);old=p.left
    if old.leaf is not None:raise ValueError('left child must be internal')
    A,B,C=old.left,old.right,p.right;layout=[];d={}
    for b,c,y,mb,mc in _fusions(B.sectors,C.sectors):
        if not any(k in p.sectors for _,_,k,_,_ in _fusions(A.sectors,{y:1})):continue
        off=d.get(y,0);d[y]=off+mb*mc;layout.append((b,c,y,mb,mc,off))
    if sum(mb*mc*d[y] for b,c,y,mb,mc,_ in layout)>out.local_elements:raise ValueError("rotation exceeds configured cap")
    right=_Node((B.tree,C.tree),d,{},B,C,p);B.parent=C.parent=right;A.parent=p
    new={}
    for b,c,y,mb,mc,off in layout:
        T=torch.zeros(mb*mc,d[y],dtype=D);T[:,off:off+mb*mc]=torch.eye(mb*mc,dtype=D);right.blocks[b,c,y]=T.reshape(mb,mc,-1)
        for a,ma in A.sectors.items():
            for J,mJ in p.sectors.items():
                if J[0]!=a[0]+y[0] or not abs(a[1]-y[1])<=J[1]<=a[1]+y[1] or (a[1]+y[1]+J[1])%2:continue
                z=torch.zeros(ma,mb,mc,mJ,dtype=D)
                for (aa,bb,x),u in old.blocks.items():
                    if (aa,bb)!=(a,b) or (x,c,J) not in p.blocks:continue
                    f=recouple6(a[1],b[1],c[1],J[1],x[1],y[1]);z+=f*torch.einsum('abx,xcj->abcj',u,p.blocks[x,c,J])
                key=a,y,J
                if key not in new:new[key]=torch.zeros(ma,d[y],mJ,dtype=D)
                new[key][:,off:off+mb*mc]=z.reshape(ma,mb*mc,mJ)
    p.left=A;p.right=right;p.blocks=new
    nodes=[]
    def rebuild(n):
        if n.leaf is not None:return n.tree
        n.tree=(rebuild(n.left),rebuild(n.right));nodes.append(n);return n.tree
    out.tree=rebuild(out.root);out.nodes=nodes
    return out

@torch.no_grad()
def swap_mpo_neighbors(w,sites,i,*,max_rank=None,max_elements=2_000_000,atol=0.):
    """Exact graded adjacent MPO swap, local SVD only. Optional approximate
    truncation returns discarded Frobenius norm of this local supertensor,
    not a global operator error bound. No cap silently approximates an MPO.
    """
    a,b=w[i:i+2];l,x,da,_=a.shape;_,r,db,_=b.shape
    if l*r*da**2*db**2>max_elements:raise ValueError('MPO swap workspace cap')
    t=torch.einsum('axpq,xbrs->abpqrs',a,b)
    if sites[i].fermion and sites[i+1].fermion:
        p=torch.tensor(sites[i].charges)%2;q=torch.tensor(sites[i+1].charges)%2
        sign=(1-2*p[:,None]*q[None,:]).to(t)
        t=t*sign[None,None,:,None,:,None]*sign[None,None,None,:,None,:]
    z=t.permute(0,4,5,2,3,1).reshape(l*db**2,da**2*r);u,s,v=torch.linalg.svd(z,full_matrices=False)
    # Discard numerical zeros only if explicitly permitted by atol.
    k=len(s)
    while k>1 and float(s[k-1:].norm())<=atol:k-=1
    if max_rank is not None and k>max_rank:
        if float(s[max_rank:].norm())>atol:raise ValueError('MPO swap rank cap exceeds tolerance')
        k=max_rank
    left=u[:,:k].reshape(l,db,db,k).permute(0,3,1,2).contiguous()
    right=(s[:k,None]*v[:k]).reshape(k,da,da,r).permute(0,3,1,2).contiguous()
    return (*w[:i],left,right,*w[i+2:]),float(s[k:].norm())

@torch.no_grad()
def reorder_mpo(mpo,sites,order,*,max_rank=256,max_elements=2_000_000,atol=1e-13):
    """Return reordered MPO cores indexed by original site IDs for tree env.
    Each adjacent FSWAP is independently checked; no global dense operator.
    """
    order=tuple(order);n=len(sites)
    if sorted(order)!=list(range(n)) or atol<0 or max_rank<1:raise ValueError('invalid MPO order or controls')
    w=_prepare(mpo,sites,tuple(range(n))).cores;ids=list(range(n));errors=[]
    for j,k in enumerate(order):
        i=ids.index(k)
        while i>j:
            w,e=swap_mpo_neighbors(w,[sites[t] for t in ids],i-1,max_rank=max_rank,max_elements=max_elements,atol=atol);errors.append(e);ids[i-1],ids[i]=ids[i],ids[i-1];i-=1
    by_id=tuple(w[ids.index(i)] for i in range(n))
    return _MPO(by_id),dict(swaps=len(errors),local_discarded_norms=errors,max_rank=max(a.shape[1] for a in w))

class ReorderedSU2(MatrixFreeSU2):
    """Matrix-free tree solver with graded MPO orbital permutations."""
    def __init__(self,*args,mpo_swap_rank=256,mpo_swap_tol=1e-13,**kwargs):
        super().__init__(*args,**kwargs);self.mpo_swap_rank=mpo_swap_rank;self.mpo_swap_tol=mpo_swap_tol;self.mpo_swap_reports=[]
    def prepare(self,op):
        if hasattr(op,'cores') and self.order!=tuple(range(len(self.sites))):
            w,r=reorder_mpo(op,self.sites,self.order,max_rank=self.mpo_swap_rank,atol=self.mpo_swap_tol,max_elements=self.local_elements);self.mpo_swap_reports.append(r);return w
        return _prepare(op,self.sites,self.order)
    def expectation(self,terms):return self.expectation_prepared(self.prepare(terms))
    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9):
        H=self.prepare(hamiltonian);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):self.optimize_node(n,H,tolerance/10)
            e=self.expectation_prepared(H);self.history.append(e)
            if len(self.history)>1 and abs(self.history[-1]-self.history[-2])<=tolerance:self.converged=True;break
        return self.history[-1]

@torch.no_grad()
def adaptive_reduced_dmrg(hamiltonian,sites,positions,*,target,observables=None,tolerances=None,energy_tol=1e-6,cap=2,compression_caps=(1,),candidate_trees=None,sweeps=4,rotation_budget=2,two_node_budget=0,backend='magnetic',audit_reference=None,weights=(1.,.1,.1,.1),cells=(),correlation=None,pair_observables=None,max_topology_additions=2,model_class=None,**options):
    """Bounded adaptive driver: solve, expand fusion edges, warm rotate, audit.
    Reference is best completed variational energy unless externally provided.
    Fully reduced Wigner backend supports both product terms and reordered
    MPOs; final audits use independent magnetic local environments. No globally optimal rank/topology claim.
    """
    from ..spinor import tree_input
    hamiltonian = tree_input(hamiltonian, sites, positions)
    from .spin_tree import trees
    from .su2_dmrg import DMRGResult
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if max_topology_additions<0 or set(obs)!=set(tol) or 'energy' in obs or cap<1 or any(k<1 or k>cap for k in compression_caps) or min(rotation_budget,two_node_budget)<0 or len(weights)!=4 or any(not math.isfinite(v) or v<0 for v in (energy_tol,*tol.values(),*weights)):raise ValueError('invalid adaptive controls')
    from .direct_integrals import IntegralColumns
    h=hamiltonian if hasattr(hamiltonian,'cores') or hasattr(hamiltonian,'components') or isinstance(hamiltonian,IntegralColumns) else tuple(hamiltonian)
    model_class=ReorderedSU2 if model_class is None else model_class
    charts=list(trees(positions,correlation,cells,seeds=0) if candidate_trees is None else tuple(candidate_trees))
    models=[];records=[]
    for t in charts:
        m=model_class(sites,t,target,cap,backend=backend,**options);m.sweep(h,sweeps);models.append(m)
        if len(models)==1 and pair_observables:
            c=torch.zeros(len(sites),len(sites),dtype=D) if correlation is None else torch.as_tensor(correlation,dtype=D).clone()
            for (i,j),o in pair_observables.items():
                if not 0<=i<j<len(sites):raise ValueError('invalid pair')
                v=abs(m.expectation(o));c[i,j]+=v;c[j,i]+=v
            correlation=c;charts.extend([v for v in trees(positions,c,cells,seeds=0) if v not in charts][:max_topology_additions])
    if not models:raise ValueError('no candidate trees')
    # Warm-start local rotation from best completed chart, no global state.
    pilot=min(models,key=lambda m:m.expectation(h))
    for n in [v for v in pilot.nodes if v.left.leaf is None][:rotation_budget]:
        try:
            z=rotate_right(pilot,n.tree);z.canonicalize();before=z.expectation(h)
            if abs(before-pilot.expectation(h))>1e-8:raise RuntimeError("rotation changed energy")
            z.sweep(h,sweeps);models.append(z)
        except ValueError as exc:
            if 'cap' not in str(exc):raise
            records.append(dict(stage='rotation_skipped',tree=repr(n.tree),reason=str(exc)))
    if two_node_budget:
        pilot=min(models,key=lambda m:m.expectation(h));z=pilot
        for t in [n.tree for n in pilot.nodes[:-1]][:two_node_budget]:
            try:z,report=z.two_node_step(t,h,cap,observables=obs,tolerances=tol,energy_tol=energy_tol);records.append(dict(stage='two_node',bond=repr(t),**report))
            except ValueError as exc:
                if 'cap' not in str(exc):raise
                records.append(dict(stage='two_node_skipped',bond=repr(t),reason=str(exc)))
        models.append(z)
    pilot=min(models,key=lambda m:m.expectation(h));ref={'energy':pilot.expectation(h),**{k:pilot.expectation(o) for k,o in obs.items()}}
    if audit_reference is not None:
        if set(audit_reference)!=set(ref) or any(not math.isfinite(float(v)) for v in audit_reference.values()):raise ValueError('invalid external reference')
        ref=dict(audit_reference)
    best=None
    for m in models:
        variants=[('variational',m)]
        for k in compression_caps:
            z,_=observable_truncate(m,h,k,observables=obs,tolerances=tol,energy_tol=energy_tol);variants.append(('observable_projected',z))
        for stage,z in variants:
            val={'energy':z.expectation(h),**{k:z.expectation(o) for k,o in obs.items()}};err={k:abs(v-ref[k]) for k,v in val.items()};ok=err['energy']<=energy_tol+1e-12 and all(err[k]<=tol[k]+1e-12 for k in obs)
            r=z.resources(positions,cells,correlation);cost=sum(w*r[k] for w,k in zip(weights,('reduced_parameters','geometry','topology','correlation')))
            records.append(dict(tree=repr(z.tree),stage=stage,energy=val['energy'],errors=err,feasible=ok,objective=cost,matvecs=z.matvecs,**r))
            if ok and (best is None or (cost,val['energy'])<best[:2]):best=(cost,val['energy'],z,val,err)
    if best is None:raise ValueError('no audited feasible candidate')
    return DMRGResult(best[2],best[1],ref['energy'],{k:best[3][k] for k in obs},best[4],tuple(records),{k:ref[k] for k in obs})


def molecular_reduced_dmrg(terms,occupations,positions,*,twoS,observables=None,**kwargs):
    """Existing PERC spin-orbital product-term/MPO adapter to the new driver."""
    from ..spinor import molecular_input
    terms = molecular_input(terms, occupations, positions)
    from .su2_dmrg import group_spinorbital_terms
    from .spin_tree import orbital_site
    if len(occupations)%2 or any(v not in (0,1) for v in occupations):raise ValueError('invalid occupations')
    n=len(occupations)//2;na=sum(occupations[::2]);nb=sum(occupations[1::2]);obs=None if observables is None else {k:group_spinorbital_terms(v) for k,v in observables.items()}
    if kwargs.get('pair_observables') is not None:kwargs['pair_observables']={k:group_spinorbital_terms(v) for k,v in kwargs['pair_observables'].items()}
    return adaptive_reduced_dmrg(group_spinorbital_terms(terms),[orbital_site()]*n,positions,target=(na+nb,twoS,na-nb),observables=obs,**kwargs)
