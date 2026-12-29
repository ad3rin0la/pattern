"""Explicit reduced Wigner contraction schedules and incremental environments.

Real-valued reference backend. Opt-einsum compiles contraction paths; numeric
kernels are PyTorch CPU/CUDA operations, not a fused C++ Wigner implementation.
No autograd or dense local Hamiltonian. Factorized norm whitening uses only
multiplicity-size Gram blocks, not a full local norm matrix.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import torch
import numpy as np
import opt_einsum as oe
from scipy.sparse.linalg import LinearOperator, eigsh
from .reduced_engine import ReorderedSU2, recouple9, decompose_operator, operator_basis
from .su2_dmrg import _MPO, D
from .spin_tree import cg

@lru_cache(maxsize=8192)
def _expression(eq, shapes):
    return oe.contract_expression(eq, *shapes, optimize='greedy')

def contract(eq, *xs):
    return _expression(eq, tuple(tuple(x.shape) for x in xs))(*xs, backend='torch')

@dataclass(frozen=True)
class Task:
    left: tuple
    right: tuple
    bra: tuple
    ket: tuple
    out: tuple
    factor: float
    coupling: torch.Tensor

class Environment:
    """One immutable prepared operator/batch, one mutable tree chart.

    After a core update, invalidate its ancestors' upward messages and all
    downward messages whose complementary subtree contains the update.
    New topology or block shape requires a new Environment instance.
    """
    def __init__(self, model, prepared, *, device='cpu'):
        self.model=model; self.device=torch.device(device)
        self.mpo=isinstance(prepared,_MPO)
        self.coeff=None if self.mpo else prepared[0].to(device)
        self.ops=prepared.cores if self.mpo else prepared[1]
        self.up={};self.down={};self.plans={};self.up_builds=0;self.down_builds=0
        self.eq='ltijq,truvs,iux,jvy,qsk' if self.mpo else 'tijq,tuvr,iux,jvy,qrs'
        self.outlabels='lrxyk' if self.mpo else 'txys'
        self.labels=self.eq.split(',')
        self.nodes=[]
        def walk(n):
            self.nodes.append(n)
            if n.leaf is None:walk(n.left);walk(n.right)
        walk(model.root)

    def _blocks(self,n):return {k:v.to(self.device) for k,v in n.blocks.items()}
    def _tasks(self,n,L,R):
        key=id(n)
        if key in self.plans:return self.plans[key]
        by={}
        for a,b,c in n.blocks:by.setdefault((a,b),[]).append((a,b,c))
        tasks=[]
        for A,a,k in L:
            for B,b,l in R:
                for bra in by.get((A,B),()):
                    C=bra[2]
                    for ket in by.get((a,b),()):
                        c=ket[2]
                        for m in range(abs(k-l),k+l+1,2):
                            if not abs(c[1]-m)<=C[1]<=c[1]+m or (c[1]+m+C[1])%2:continue
                            f=recouple9(a[1],k,A[1],b[1],l,B[1],c[1],m,C[1])
                            if abs(f)>1e-15:tasks.append(Task((A,a,k),(B,b,l),bra,ket,(C,c,m),f,cg(k,l,m).to(self.device)))
        self.plans[key]=tuple(tasks);return self.plans[key]

    def upward(self,n):
        key=id(n)
        if key in self.up:return self.up[key]
        if n.leaf is not None:
            o=self.ops[n.tree];b=n.leaf
            if self.mpo:
                x=torch.einsum('pa,ltpq,qb->ltab',b,o,b)
                v={k:z.reshape(o.shape[0],o.shape[1],*z.shape[1:]).to(self.device) for k,z in decompose_operator(x.flatten(0,1),n.sectors).items()}
            else:v={k:z.to(self.device) for k,z in decompose_operator(torch.einsum('pa,tpq,qb->tab',b,o,b),n.sectors).items()}
        else:
            L,R=self.upward(n.left),self.upward(n.right);B=self._blocks(n);v={}
            for t in self._tasks(n,L,R):
                z=t.factor*contract(self.eq+'->'+self.outlabels,L[t.left],R[t.right],B[t.bra],B[t.ket],t.coupling)
                v[t.out]=v.get(t.out,0)+z
        self.up[key]=v;self.up_builds+=1;return v

    def _root_down(self):
        q,j,m=self.model.target;idx=(m+j)//2;out={}
        for (A,a,k),v in self.upward(self.model.root).items():
            g=torch.zeros_like(v)
            if A==a==(q,j) and k%2==0:
                factor=float(operator_basis(j,j,k)[idx,idx,k//2])
                if self.mpo:g[0,0,0,0,k//2]=factor
                else:g[:,0,0,k//2]=self.coeff*factor
            out[A,a,k]=g
        return out

    def _pull(self,t,args,g,axis):
        # Exact partial contraction, holding the selected operand out.
        labels=[v for i,v in enumerate(self.labels) if i!=axis]
        xs=[v for i,v in enumerate(args) if i!=axis]
        return t.factor*contract(','.join([*labels,self.outlabels])+'->'+self.labels[axis],*xs,g)

    def downward(self,n):
        key=id(n)
        if key in self.down:return self.down[key]
        if n.parent is None:v=self._root_down()
        else:
            p=n.parent;L,R=self.upward(p.left),self.upward(p.right);E=self.downward(p);B=self._blocks(p)
            axis=0 if n is p.left else 1;v={}
            for t in self._tasks(p,L,R):
                if t.out not in E:continue
                z=self._pull(t,[L[t.left],R[t.right],B[t.bra],B[t.ket],t.coupling],E[t.out],axis)
                k=t.left if axis==0 else t.right;v[k]=v.get(k,0)+z
        self.down[key]=v;self.down_builds+=1;return v

    def invalidate(self,n):
        p=n;anc=set()
        while p is not None:anc.add(id(p));self.up.pop(id(p),None);p=p.parent
        for key in list(self.down):
            if key not in anc:self.down.pop(key,None)
        # Root adjoint is independent of numeric core entries, but depends on
        # the structural output key set (unchanged within this chart).

    def local_action(self,n):
        L,R=self.upward(n.left),self.upward(n.right);E=self.downward(n)
        tasks=self._tasks(n,L,R);shapes=[(k,tuple(v.shape),v.numel()) for k,v in n.blocks.items()]
        # Precontract left/right/environment/CG into partial contraction paths;
        # never materialize a p-by-p local Hamiltonian.
        def mv(vec):
            a={};off=0;vec=vec.to(self.device)
            for k,s,p in shapes:a[k]=vec[off:off+p].reshape(s);off+=p
            y={k:torch.zeros_like(v) for k,v in a.items()}
            for t in tasks:
                if t.out not in E:continue
                args=[L[t.left],R[t.right],a[t.bra],a[t.ket],t.coupling]
                y[t.bra]+=self._pull(t,args,E[t.out],2)*.5
                y[t.ket]+=self._pull(t,args,E[t.out],3)*.5
            return torch.cat([y[k].flatten() for k,_,_ in shapes]).cpu()
        return mv

    def value(self):
        return sum(float((v*self.downward(self.model.root)[k]).sum()) for k,v in self.upward(self.model.root).items())

    def norm_factors(self,n):
        """Scalar identity reduced messages: separable norm on each fusion block.

        The root adjoint is fixed-M; scalar operator rank zero already performs
        the required magnetic summation. No global/local p² norm matrix.
        """
        L,R,E=self.upward(n.left),self.upward(n.right),self.downward(n)
        def metric(d,k,m):
            x=d.get((k,k,0))
            if x is None:return torch.zeros(m,m,dtype=D)
            return x.reshape(m,m).cpu()
        return {key:tuple(metric(d,k,m) for d,k,m in zip((L,R,E),key,a.shape)) for key,a in n.blocks.items()}

class BlockMetric:
    """Local block-separable norm whitening; null directions are removed."""
    def __init__(self, factors, cutoff=1e-12):
        self.blocks=[];self.dimension=0;self.full=0
        for key,mats in factors.items():
            q=[]
            for g in mats:
                ev,U=torch.linalg.eigh((g+g.T)/2);keep=ev>max(1e-18,float(ev[-1])*cutoff)
                q.append(U[:,keep]/ev[keep].sqrt())
            shape=tuple(a.shape[0] for a in q);r=tuple(a.shape[1] for a in q);p=math.prod(shape);d=math.prod(r)
            self.blocks.append((key,tuple(q),shape,r,p,d));self.full+=p;self.dimension+=d
    def expand(self,v):
        out=[];off=0
        for _,(a,b,c),shape,r,p,d in self.blocks:
            out.append(torch.einsum('ia,jb,kc,abc->ijk',a,b,c,v[off:off+d].reshape(r)).flatten() if d else v.new_zeros(p));off+=d
        return torch.cat(out)
    def project(self,v):
        out=[];off=0
        for _,(a,b,c),shape,r,p,d in self.blocks:
            if d:out.append(torch.einsum('ia,jb,kc,ijk->abc',a,b,c,v[off:off+p].reshape(shape)).flatten())
            off+=p
        return torch.cat(out) if out else v.new_zeros(0)

class CompiledSU2(ReorderedSU2):
    """Cached explicit Wigner plans, separable block norm and Lanczos.

    CPU local Ritz solver; contractions optionally use CUDA. Cache lifetime is
    one sweep call, with incremental invalidation after each updated node.
    Existing two-node/rotation drivers can call optimize_node independently.
    """
    def __init__(self,*args,contraction_device='cpu',**kwargs):
        kwargs.pop('backend',None);super().__init__(*args,backend='reduced',**kwargs)
        self.contraction_device=str(torch.device(contraction_device));self.plan_stats=[]
        if self.contraction_device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    def prepare(self,op):
        if hasattr(op,'components'):
            parts,report=op.build() if hasattr(op,"build") else (tuple(op.components()),{})
            self.integral_report=report
            return PreparedSum(tuple(super(CompiledSU2,self).prepare(v) for v in parts))
        return super().prepare(op)
    def _contexts(self,H):
        items=H.items if isinstance(H,PreparedSum) else (H,);ctx=[]
        for x in items:
            if isinstance(x,_MPO):ctx.append(Environment(self,x,device=self.contraction_device))
            else:ctx.extend(Environment(self,(c,w),device=self.contraction_device) for c,w in self._chunks(x))
        return ctx
    def expectation_prepared(self,H):
        if isinstance(H,PreparedSum):return sum(super(CompiledSU2,self).expectation_prepared(x) for x in H.items)
        return super().expectation_prepared(H)
    def _solve(self,n,ctx,norm,tol):
        metric=BlockMetric(norm.norm_factors(n));d=metric.dimension;p=metric.full
        if not d:raise ValueError('zero local norm')
        if p>self.local_limit:raise ValueError('local reduced dimension exceeds configured cap')
        actions=[e.local_action(n) for e in ctx]
        def mv(v):
            self.matvecs+=1;x=metric.expand(torch.as_tensor(v,dtype=D));y=sum((a(x) for a in actions),torch.zeros_like(x));return metric.project(y).numpy()
        if d<=2:
            A=np.column_stack([mv(v) for v in np.eye(d)]);_,V=np.linalg.eigh((A+A.T)/2);v=V[:,0]
        else:
            _,V=eigsh(LinearOperator((d,d),matvec=mv,dtype=np.float64),k=1,which='SA',tol=tol,v0=np.linspace(1,2,d));v=V[:,0]
        x=metric.expand(torch.from_numpy(v));off=0
        for k,a in n.blocks.items():n.blocks[k]=x[off:off+a.numel()].reshape(a.shape).clone();off+=a.numel()
        self.local_solves+=1;self.max_local_dimension=max(self.max_local_dimension,p);self.max_whitened_dimension=max(self.max_whitened_dimension,d)
        for e in [*ctx,norm]:e.invalidate(n)
    @torch.no_grad()
    def optimize_node(self,n,H,tol=1e-10):
        self._solve(n,self._contexts(H),Environment(self,self.identity,device=self.contraction_device),tol)
    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9):
        if sweeps<1:raise ValueError('positive sweeps required')
        H=self.prepare(hamiltonian);ctx=self._contexts(H);norm=Environment(self,self.identity,device=self.contraction_device);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):self._solve(n,ctx,norm,tolerance/10)
            e=sum(v.value() for v in ctx)/norm.value();self.history.append(e)
            if len(self.history)>1 and abs(e-self.history[-2])<=tolerance:self.converged=True;break
        self.plan_stats.append(dict(upward=sum(e.up_builds for e in [*ctx,norm]),downward=sum(e.down_builds for e in [*ctx,norm]),contexts=len(ctx)+1,paths=_expression.cache_info()._asdict()))
        return self.history[-1]

@dataclass(frozen=True)
class PreparedSum:
    items:tuple

@torch.no_grad()
def canonical_center(model, tree, cutoff=1e-12):
    """Move to a reduced mixed-canonical gauge at one internal node.

    Invertible sector gauges only; reject singular metrics rather than drop
    channels silently. Returns an independent model. The sweep uses the
    equivalent block-metric coordinate transform without mutating neighbors.
    """
    import copy
    out=copy.deepcopy(model);n=next(x for x in out.nodes if x.tree==tree)
    env=Environment(out,out.identity);f=env.norm_factors(n)
    mats=[{}, {}, {}]
    for key,values in f.items():
        for i,(k,g) in enumerate(zip(key,values)):mats[i][k]=g
    for i,ch in enumerate((n.left,n.right,n)):
        if ch.leaf is not None or ch.parent is None:continue
        for k,g in mats[i].items():
            e,U=torch.linalg.eigh((g+g.T)/2)
            if float(e[0])<=max(1e-18,float(e[-1])*cutoff):raise ValueError('singular center gauge; use block metric')
            X=(U/e.sqrt())@U.T;Y=(U*e.sqrt())@U.T
            out._change(ch,k,X,Y) if i<2 else out._change(ch,k,Y,X)
    return out

@torch.no_grad()
def local_response(model, tree, hamiltonian, perturbation, *, tol=1e-9, maxiter=300):
    """Projected static tangent response in a fixed local fusion basis.

    Solve (H-E) delta = -(V-<V>) psi in the orthogonal complement of the
    stationary local Ritz state. No claim of global response or degenerate
    perturbation treatment. Perturbation must preserve target N,S,M.
    """
    import copy
    from scipy.sparse.linalg import minres
    n=next(x for x in model.nodes if x.tree==tree);norm=Environment(model,model.identity);metric=BlockMetric(norm.norm_factors(n));d=metric.dimension
    if d<2:raise ValueError('no nontrivial response tangent')
    h=model._contexts(model.prepare(hamiltonian));v=model._contexts(model.prepare(perturbation))
    def action(ctx):
        a=[c.local_action(n) for c in ctx]
        return lambda y:metric.project(sum((f(metric.expand(y)) for f in a),torch.zeros(metric.full,dtype=D)))
    H,V=action(h),action(v);raw=torch.cat([x.flatten() for x in n.blocks.values()]);N=norm.local_action(n);psi=metric.project(N(raw));psi/=psi.norm()
    E=float(torch.dot(psi,H(psi)));res=float((H(psi)-E*psi).norm())
    if res>max(tol*100,1e-7):raise ValueError('local state is not stationary')
    def P(x):return x-psi*torch.dot(psi,x)
    rhs=-P(V(psi));scale=float(rhs.norm())
    if scale<1e-15:raise ValueError('zero projected response')
    def matvec(x):
        x=torch.as_tensor(x,dtype=D);p=P(x);return (P(H(p)-E*p)+psi*torch.dot(psi,x)).numpy()
    y,info=minres(LinearOperator((d,d),matvec=matvec,dtype=np.float64),rhs.numpy(),rtol=tol,maxiter=maxiter)
    u=P(torch.from_numpy(y));residual=float((P(H(u)-E*u)-rhs).norm())/scale
    if info or residual>max(1e-7,tol*10):raise ValueError('response solve failed residual audit')
    raw=metric.expand(u);out=copy.deepcopy(model);n2=next(x for x in out.nodes if x.tree==tree);off=0
    for k,a in n2.blocks.items():n2.blocks[k]=raw[off:off+a.numel()].reshape(a.shape).clone();off+=a.numel()
    return out,dict(local_dimension=d,relative_residual=residual,response_norm=float(u.norm()),energy_second_derivative=float(2*torch.dot(u,V(psi))))

@torch.no_grad()
def response_target_bond(model, responses, tree, cap, *, weights=None, loss_tol=1e-4):
    """Shared-gauge state-averaged bond RDM, with exact norm-loss audit.

    Input response states must share the projected subtree's reduced basis
    and that basis must be isometric. Returns all projected states and an
    acceptance report; a failed report leaves the input states unchanged.
    """
    import copy
    states=(model,*responses);weights=[1.]*len(states) if weights is None else list(weights)
    if len(weights)!=len(states) or any(w<0 or not math.isfinite(w) for w in weights) or sum(weights)<=0 or cap<1 or loss_tol<0:raise ValueError('invalid targeting controls')
    nodes=[next(n for n in m.nodes if n.tree==tree) for m in states];base=nodes[0]
    if base.parent is None:raise ValueError('internal nonroot bond required')
    def same(a,b):
        if a.tree!=b.tree or a.sectors!=b.sectors:return False
        if a.leaf is not None:return b.leaf is not None and torch.equal(a.leaf,b.leaf)
        return a.blocks.keys()==b.blocks.keys() and all(torch.equal(a.blocks[k],b.blocks[k]) for k in a.blocks) and same(a.left,b.left) and same(a.right,b.right)
    if any(m.tree!=model.tree or m.target!=model.target or not same(base,n) for m,n in zip(states,nodes)):raise ValueError('response subtree gauges differ')
    envs=[Environment(m,m.identity) for m in states];norms=[e.value() for e in envs]
    if min(norms)<=1e-28:raise ValueError('zero response state')
    U=envs[0].upward(base)
    for k,m in base.sectors.items():
        g=U.get((k,k,0));
        if g is None or not torch.allclose(g.reshape(m,m),torch.eye(m,dtype=D),atol=1e-8,rtol=1e-8):raise ValueError('target subtree must be isometric')
    projected=[copy.deepcopy(m) for m in states]
    for k,m in base.sectors.items():
        if m<=cap:continue
        rho=torch.zeros(m,m,dtype=D)
        for env,n,norm,w in zip(envs,nodes,norms,weights):
            g=env.downward(n).get((k,k,0))
            if g is not None:rho+=w*g.reshape(m,m)/norm
        _,V=torch.linalg.eigh((rho+rho.T)/2);V=V[:,-cap:]
        for s in projected:s._change(next(n for n in s.nodes if n.tree==tree),k,V,V.T)
    losses=[max(0.,1-Environment(m,m.identity).value()/norm) for m,norm in zip(projected,norms)]
    ok=max(losses)<=loss_tol+1e-12
    return (tuple(projected) if ok else states),dict(accepted=ok,norm_losses=losses)

def adaptive_compiled_dmrg(hamiltonian,sites,positions,**kwargs):
    """Use the existing audited topology/rank driver with cached Wigner plans."""
    from .reduced_engine import adaptive_reduced_dmrg
    from .direct_integrals import freeze_hamiltonian
    kwargs.pop('backend',None)
    return adaptive_reduced_dmrg(freeze_hamiltonian(hamiltonian),sites,positions,model_class=CompiledSU2,backend='reduced',**kwargs)

def integral_direct_dmrg(source,positions,*,target,factor_tol=1e-9,factor_rank=None,mpo_options=None,**kwargs):
    """Build spin-summed density-channel MPOs from an integral column provider.

    Positions are orbital coordinates, not nuclear coordinates. An external
    reference is needed for accuracy against the original uncompressed H;
    ordinary adaptive audits compare to the factorized Hamiltonian.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    from .direct_integrals import pivoted_columns,FactorHamiltonian
    from .spin_tree import orbital_site
    f=pivoted_columns(source,tol=factor_tol,max_rank=factor_rank)
    H=FactorHamiltonian(f,**({} if mpo_options is None else mpo_options));return adaptive_compiled_dmrg(H,[orbital_site()]*source.n,positions,target=target,**kwargs)

def molecular_compiled_dmrg(terms,occupations,positions,*,twoS,observables=None,**kwargs):
    """Native spin-orbital terms/MPO adapter; factor Hamiltonians already spatial."""
    from ..spinor import molecular_input
    terms = molecular_input(terms, occupations, positions)
    from .spin_tree import orbital_site
    from .su2_dmrg import group_spinorbital_terms
    if len(occupations)%2 or any(v not in (0,1) for v in occupations):raise ValueError('invalid occupations')
    n=len(occupations)//2;na=sum(occupations[::2]);nb=sum(occupations[1::2]);obs=None if observables is None else {k:group_spinorbital_terms(v) for k,v in observables.items()}
    if kwargs.get('pair_observables') is not None:kwargs['pair_observables']={k:group_spinorbital_terms(v) for k,v in kwargs['pair_observables'].items()}
    h=terms if hasattr(terms,'components') else group_spinorbital_terms(terms)
    return adaptive_compiled_dmrg(h,[orbital_site()]*n,positions,target=(na+nb,twoS,na-nb),observables=obs,**kwargs)
