"""Degree-blocked hyperspherical tree tensor networks.

Local coordinates are the independent split fractions u=cos(alpha)^2
and S^0 signs at Cartesian leaves. Probability sphere measure factorizes
into independent Beta(da/2,db/2) measures and uniform signs. A term of the
operator is a product of scalar functions on these coordinates. Contract
bra/ket degree pairs recursively; no global harmonic label list or dense
Hamiltonian. Product expansion accuracy of a general potential is external.
"""
from dataclasses import dataclass,field
from functools import lru_cache
import math
import numpy as np
import torch
from scipy.special import roots_jacobi,betaln
from .hyperspherical import leaves,_radial_coupling,casimir


def nodes(tree):
    if not isinstance(tree,int):
        yield from nodes(tree[0])
        yield from nodes(tree[1])
    yield tree


@dataclass
class AngularTree:
    """At leaf: {K: vector[rK]}, K=0 or 1.
    At internal node: {(Ka,Kb,K): tensor[ra,rb,rK]}.
    Root ranks are one per retained K; root sectors are summed coherently.
    Blocks are fixed differentiable coordinates; no implicit truncation.
    """
    tree: object
    cores: dict
    ranks: dict=field(init=False)

    def __post_init__(self):
        if set(self.cores)!=set(nodes(self.tree)) or len(set(leaves(self.tree)))!=len(leaves(self.tree)):
            raise ValueError("tree/core support mismatch")
        ranks={}
        exemplar=None
        for t in nodes(self.tree):
            r={}
            if not self.cores[t]:
                raise ValueError("empty core")
            for key,v in self.cores[t].items():
                if not isinstance(v,torch.Tensor) or not (v.is_floating_point() or v.is_complex()) or not torch.isfinite(v).all():
                    raise ValueError("finite floating or complex cores required")
                if exemplar is None:exemplar=v
                if v.dtype!=exemplar.dtype or v.device!=exemplar.device:
                    raise ValueError("shared dtype/device required")
                if isinstance(t,int):
                    if key not in (0,1) or v.ndim!=1:raise ValueError("invalid leaf")
                    k=key
                else:
                    a,b,k=key
                    if min(a,b,k)<0 or k<a+b or (k-a-b)%2 or a not in ranks[t[0]] or b not in ranks[t[1]] or v.ndim!=3 or v.shape[:2]!=(ranks[t[0]][a],ranks[t[1]][b]):
                        raise ValueError("invalid angular coupling")
                if v.shape[-1]<1 or (k in r and r[k]!=v.shape[-1]):
                    raise ValueError("inconsistent sector rank")
                r[k]=v.shape[-1]
            ranks[t]=r
        if any(v!=1 for v in ranks[self.tree].values()):
            raise ValueError("scalar root per K required")
        self.ranks=ranks

    def parameters(self):
        return tuple(v for t in nodes(self.tree) for v in self.cores[t].values())

    def evaluate(self,x):
        """Solid polynomial contraction; angular amplitude for unit x."""
        if min(leaves(self.tree))<0 or max(leaves(self.tree))>=x.shape[-1]:
            raise ValueError("coordinate index outside input")
        env={}
        for t in nodes(self.tree):
            e={}
            if isinstance(t,int):
                for k,v in self.cores[t].items():
                    e[k]=(x[...,t] if k else torch.ones_like(x[...,t]))[...,None]*v
            else:
                u=x[...,list(leaves(t[0]))].square().sum(-1)
                v=x[...,list(leaves(t[1]))].square().sum(-1)
                for (a,b,k),C in self.cores[t].items():
                    p=_radial_coupling(u,v,len(leaves(t[0])),len(leaves(t[1])),a,b,(k-a-b)//2)
                    z=torch.einsum("...i,...j,ijk->...k",env[t[0]][a],env[t[1]][b],C)*p[...,None]
                    e[k]=e.get(k,0)+z
            env[t]=e
        return sum(v[...,0] for v in env[self.tree].values())


@dataclass(frozen=True)
class ProductAngularTerm:
    """Product of local scalar potentials; missing factor is identity.
    Internal factors receive u in (0,1); leaf factors receive +/-1.
    Coefficient may be differentiable. Real factors + coefficient for H.
    """
    factors: dict
    coefficient: object=1.


@lru_cache(maxsize=256)
def _beta_rule(da,db,order):
    x,w=roots_jacobi(order,db/2-1,da/2-1)
    return (x+1)/2,w/w.sum()


def _local(t,key,u):
    a,b,k=key
    da,db=len(leaves(t[0])),len(leaves(t[1]))
    return u.pow(a/2)*(1-u).pow(b/2)*_radial_coupling(u,1-u,da,db,a,b,(k-a-b)//2)


def _scalar_factor(fn,x):
    if fn is None:return torch.ones_like(x)
    v=torch.as_tensor(fn(x),device=x.device)
    if v.ndim==0:v=v.expand_as(x)
    if v.shape!=x.shape or not torch.isfinite(v).all():
        raise ValueError("invalid angular factor")
    return v


@dataclass(frozen=True)
class BetaPower:
    """Exact integrable split-coordinate monomial u^a (1-u)^b."""
    a: float=0.
    b: float=0.
    def __call__(self,u):
        return u.pow(self.a)*(1-u).pow(self.b)


@lru_cache(maxsize=2048)
def _shifted_rule(a,b,order):
    if a<=0 or b<=0:raise ValueError("nonintegrable angular singularity")
    x,w=roots_jacobi(order,b-1,a-1)
    return (x+1)/2,w/w.sum()


def _power_matrix(t,ka,kb,fn,like):
    a,b,k=ka;aa,bb,kk=kb
    da,db=len(leaves(t[0])),len(leaves(t[1]))
    p=da/2+(a+aa)/2+fn.a
    q=db/2+(b+bb)/2+fn.b
    n=(k-a-b)//2;nn=(kk-aa-bb)//2
    x,w=_shifted_rule(p,q,max(1,(n+nn+2)//2))
    u,w=like.new_tensor(x),like.new_tensor(w)
    A=_radial_coupling(u,1-u,da,db,a,b,n)
    B=_radial_coupling(u,1-u,da,db,aa,bb,nn)
    return (w*A*B).sum()*math.exp(betaln(p,q)-betaln(da/2,db/2))


def coulomb_subtree_term(tree,relative_subtree,radius,*,total_mass,reduced_mass,charge_product):
    """Atomic-unit q_i q_j/r_ij when the three Cartesian components of
    the mass-weighted relative Jacobi vector form a subtree. Product of
    inverse square-root fractions along ancestors; local beta-shift
    quadrature treats the integrable Coulomb singularity analytically.
    Other particle pairs require coordinate recoupling or a fitted operator.
    """
    if len(leaves(relative_subtree))!=3 or relative_subtree not in set(nodes(tree)) or min(total_mass,reduced_mass)<=0 or not bool(torch.as_tensor(radius).detach()>0):
        raise ValueError("invalid aligned Coulomb pair")
    factors={}
    def visit(t):
        if t==relative_subtree:return True
        if isinstance(t,int):return False
        if visit(t[0]):
            factors[t]=BetaPower(-.5,0.);return True
        if visit(t[1]):
            factors[t]=BetaPower(0.,-.5);return True
        return False
    if not visit(tree):raise ValueError("relative subtree missing")
    return ProductAngularTerm(factors,charge_product*math.sqrt(reduced_mass/total_mass)/radius)


def _node_transfer(bra,ket,t,fn,left,right,quadrature):
    out={}
    proto=next(iter(bra.cores[t].values()))
    # Match device/dtype for contraction; quadrature stays real.
    real=proto.real
    if isinstance(t,int):
        x=real.new_tensor([-1.,1.])
        v=_scalar_factor(fn,x)
        for a,A in bra.cores[t].items():
            for b,B in ket.cores[t].items():
                if fn is None and a!=b:continue
                m=(x.pow(a+b)*v).mean()
                out[a,b]=A.conj()[:,None]*B[None,:]*m
    else:
        da,db=len(leaves(t[0])),len(leaves(t[1]))
        un,wn=_beta_rule(da,db,quadrature)
        u,w=real.new_tensor(un),real.new_tensor(wn)
        v=None if isinstance(fn,BetaPower) else _scalar_factor(fn,u)
        cache={}
        for ka,A in bra.cores[t].items():
            for kb,B in ket.cores[t].items():
                a,b,k=ka;aa,bb,kk=kb
                L=left.get((a,aa));R=right.get((b,bb))
                if L is None or R is None:continue
                if fn is None and a==aa and b==bb:
                    if k!=kk:continue
                    factor=real.new_ones(())
                elif isinstance(fn,BetaPower):
                    factor=_power_matrix(t,ka,kb,fn,real)
                else:
                    for key in (ka,kb):
                        if key not in cache:cache[key]=_local(t,key,u)
                    factor=(w*v*cache[ka]*cache[kb]).sum()
                z=torch.einsum("ijm,ip,jq,pqn->mn",A.conj(),L,R,B)*factor
                out[k,kk]=out.get((k,kk),0)+z

    return out


def overlap_blocks(bra,ket,term=None,*,quadrature=32):
    """Contract one product operator without enumerating global harmonics."""
    if bra.tree!=ket.tree or quadrature<1:
        raise ValueError("shared tree and positive quadrature required")
    tree=bra.tree
    factors={} if term is None else term.factors
    if set(factors)-set(nodes(tree)):raise ValueError("operator outside tree")
    env={}
    for t in nodes(tree):
        L=R=None
        if not isinstance(t,int):L,R=env[t[0]],env[t[1]]
        env[t]=_node_transfer(bra,ket,t,factors.get(t),L,R,quadrature)
    return {key:v.squeeze() for key,v in env[tree].items()}


class AngularOperator:
    """Sum-of-products angular MPO on a tree; K kinetic diagonal exact.
    Off-diagonal K pairs remain in each product contraction.
    """
    def __init__(self,terms=(),*,kinetic_scale=0.,quadrature=32):
        self.terms=tuple(terms);self.kinetic_scale=kinetic_scale;self.quadrature=quadrature

    def overlap(self,a,b):
        return sum(overlap_blocks(a,b,quadrature=self.quadrature).values(),
                   a.parameters()[0].new_zeros(()))

    def matrix_element(self,a,b):
        S=overlap_blocks(a,b,quadrature=self.quadrature)
        d=len(leaves(a.tree))
        out=sum((v*casimir(d,k)*self.kinetic_scale for (k,kk),v in S.items() if k==kk),
                a.parameters()[0].new_zeros(()))
        for term in self.terms:
            out=out+term.coefficient*sum(overlap_blocks(a,b,term,quadrature=self.quadrature).values(),
                                         a.parameters()[0].new_zeros(()))
        return out

    def energy(self,state):
        norm=self.overlap(state,state).real
        if not bool(norm.detach()>1e-24):raise ValueError("zero norm")
        return self.matrix_element(state,state).real/norm


def random_tree(tree,kmax,rank=2,*,root_degrees=None,seed=0,dtype=torch.double,device="cpu"):
    """Generate fixed-rank trial tree with local degree blocks only."""
    if kmax<0 or rank<1:raise ValueError("invalid angular rank/cap")
    g=torch.Generator(device=device).manual_seed(seed)
    cores={};ranks={}
    def rand(shape):
        return (torch.randn(shape,generator=g,dtype=dtype,device=device)/math.sqrt(math.prod(shape))).requires_grad_()
    for t in nodes(tree):
        if isinstance(t,int):
            ks=range(min(kmax,1)+1)
            cores[t]={k:rand((1,)) for k in ks if t!=tree or root_degrees is None or k in root_degrees}
        else:
            a,b=t;entries={}
            for ka,ra in ranks[a].items():
                for kb,rb in ranks[b].items():
                    for k in range(ka+kb,kmax+1,2):
                        if t==tree and root_degrees is not None and k not in root_degrees:continue
                        rk=1 if t==tree else rank
                        entries[ka,kb,k]=rand((ra,rb,rk))
            cores[t]=entries
        ranks[t]={(key if isinstance(t,int) else key[2]):v.shape[-1] for key,v in cores[t].items()}
    return canonicalize_angular(AngularTree(tree,cores))


def optimize_angular(state,operator,*,steps=200,tol=1e-7):
    """Differentiable fixed-block variational optimization with a gradient
    audit. Not a full-Hilbert residual or a proof of global convergence.
    """
    params=state.parameters()
    if any(not p.is_leaf or not p.requires_grad for p in params):raise ValueError("trainable leaf tensors required")
    opt=torch.optim.LBFGS(params,max_iter=steps,tolerance_grad=tol*.05,tolerance_change=1e-14,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();e=operator.energy(state);e.backward();return e
    opt.step(closure)
    e=closure()
    residual=math.sqrt(sum(float(p.grad.norm().square()) for p in params))
    return dict(energy=e.detach(),gradient_residual=residual,converged=residual<=tol,
                parameters=sum(p.numel() for p in params))


def multistate_ritz(states,operator,*,metric_tol=1e-10):
    """Generalized Ritz states in a span of compressed angular trees.
    No dense global basis. Reject linearly dependent trial vectors.
    """
    if not states:raise ValueError("empty state span")
    S=torch.stack([torch.stack([operator.overlap(a,b) for b in states]) for a in states])
    H=torch.stack([torch.stack([operator.matrix_element(a,b) for b in states]) for a in states])
    if not torch.allclose(H,H.mH,atol=1e-8,rtol=1e-8):raise ValueError("non-Hermitian operator")
    L,info=torch.linalg.cholesky_ex((S+S.mH)/2)
    if int(info) or torch.linalg.eigvalsh(S).min()<metric_tol:
        raise RuntimeError("dependent multistate span")
    W=torch.linalg.solve_triangular(L,torch.eye(len(states),dtype=S.dtype,device=S.device),upper=False)
    h=W@H@W.mH
    e,u=torch.linalg.eigh((h+h.mH)/2)
    return e,W.mH@u,S,H


def state_average(states,operator,weights,*,steps=200,tol=1e-7):
    """Optimize a shared Ritz span of angular trees, equal weights are
    smooth across internal degeneracy (external gap still matters).
    This is not the native orbital multistate DMRG solver.
    """
    params=tuple(p for s in states for p in s.parameters())
    w=torch.as_tensor(weights).to(params[0].real)
    if w.ndim!=1 or not len(w) or len(w)>len(states) or (w<0).any() or not torch.allclose(w.sum(),w.new_ones(())):
        raise ValueError("normalized nonnegative state weights required")
    opt=torch.optim.LBFGS(params,max_iter=steps,tolerance_grad=tol*.05,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();e,*_=multistate_ritz(states,operator);loss=e[:len(w)]@w;loss.backward();return loss
    opt.step(closure);loss=closure()
    residual=math.sqrt(sum(float(p.grad.norm().square()) for p in params))
    return dict(energy=loss.detach(),residual=residual,converged=residual<=tol)


def canonicalize_angular(state):
    """Bottom-up degree-wise QR and exact parent absorption, followed by
    root normalization. Rank drops only when the row dimension requires
    it (no singular-value cutoff). Offline gauge chart; detached tensors.
    """
    tree=state.tree
    cores={t:{k:v.detach().clone() for k,v in c.items()} for t,c in state.cores.items()}
    parents={child:(t,i) for t in nodes(tree) if not isinstance(t,int) for i,child in enumerate(t)}
    for t in nodes(tree):
        if t==tree:continue
        sectors=sorted({k if isinstance(t,int) else k[2] for k in cores[t]})
        for k in sectors:
            keys=[j for j in cores[t] if (j if isinstance(t,int) else j[2])==k]
            blocks=[cores[t][j] for j in keys]
            rank=blocks[0].shape[-1]
            A=torch.cat([v.reshape(-1,rank) for v in blocks])
            Q,R=torch.linalg.qr(A,mode="reduced")
            off=0
            for j,v in zip(keys,blocks):
                n=math.prod(v.shape[:-1])
                cores[t][j]=Q[off:off+n].reshape(*v.shape[:-1],Q.shape[1])
                off+=n
            par,side=parents[t]
            for j,v in list(cores[par].items()):
                if j[side]!=k:continue
                cores[par][j]=(torch.einsum("ia,abc->ibc",R,v) if side==0 else
                               torch.einsum("ib,abc->aic",R,v))
    norm=torch.sqrt(sum(v.abs().square().sum() for v in cores[tree].values()))
    if not torch.isfinite(norm) or norm<=0:raise RuntimeError("zero angular tree")
    cores[tree]={k:v/norm for k,v in cores[tree].items()}
    return AngularTree(tree,{t:{k:v.contiguous().requires_grad_() for k,v in c.items()} for t,c in cores.items()})


def local_ritz_sweep(state,operator,*,sweeps=4,metric_tol=1e-10,
                     local_limit=256,residual_tol=1e-7):
    """Alternating variational local Ritz solves. Only bounded local norm
    matrix is assembled; H action comes from differentiating a quadratic
    recursive environment, with matrix-free Lanczos in the whitened local
    span (tiny blocks use a dense local fallback). Real CPU FP64 path.
    No global vector or full harmonic operator. Audits local residuals.
    """
    from scipy.sparse.linalg import LinearOperator,eigsh
    if sweeps<1 or local_limit<1:raise ValueError("invalid sweep controls")
    state=canonicalize_angular(state)
    if any(v.dtype!=torch.double or v.device.type!="cpu" for v in state.parameters()):
        raise ValueError("local Ritz currently real CPU FP64")
    history=[];max_residual=math.inf
    for _ in range(sweeps):
        before=float(operator.energy(state).detach())
        max_residual=0.
        # Optimize root sector weights before leaf updates can zero a sector.
        for t in (*tuple(reversed(tuple(nodes(state.tree)))),*tuple(nodes(state.tree))):
            keys=tuple(state.cores[t]);shapes=[state.cores[t][k].shape for k in keys]
            sizes=[math.prod(s) for s in shapes];n=sum(sizes)
            if n>local_limit:raise ValueError("local metric budget exceeded")
            frozen={u:{k:v.detach() for k,v in c.items()} for u,c in state.cores.items()}
            def install(z):
                c=dict(frozen);c[t]={k:v.reshape(s) for k,v,s in zip(keys,z.split(sizes),shapes)}
                return AngularTree(state.tree,c)
            def matvec(v,metric):
                z=v.detach().clone().requires_grad_()
                s=install(z)
                q=operator.overlap(s,s).real if metric else operator.matrix_element(s,s).real
                return torch.autograd.grad(q,z)[0].detach()/2
            I=torch.eye(n,dtype=torch.double)
            S=torch.stack([matvec(v,True) for v in I],1)
            if (S-S.mT).norm()>1e-8:raise RuntimeError("local norm is not symmetric")
            e,U=torch.linalg.eigh((S+S.mT)/2)
            keep=e>max(metric_tol*float(e[-1]),1e-30)
            if not keep.any():raise RuntimeError("empty local norm support")
            W=U[:,keep]/e[keep].sqrt();m=W.shape[1]
            def mv(v):
                return W.mT@matvec(W@v,False)
            if m<=3:
                H=torch.stack([mv(v) for v in torch.eye(m,dtype=W.dtype)],1)
                if (H-H.mT).norm()>1e-8:raise RuntimeError("local H is not symmetric")
                ev,V=torch.linalg.eigh((H+H.mT)/2);val=ev[0];v=V[:,0]
            else:
                A=LinearOperator((m,m),matvec=lambda v:mv(torch.from_numpy(np.array(v,copy=True))).numpy(),dtype=np.float64)
                ev,V=eigsh(A,k=1,which="SA",tol=residual_tol*.01,v0=np.ones(m)/math.sqrt(m))
                val=torch.tensor(ev[0],dtype=W.dtype);v=torch.from_numpy(V[:,0].copy())
            residual=float((mv(v)-val*v).norm())
            if residual>residual_tol:raise RuntimeError("local Ritz audit failed")
            max_residual=max(max_residual,residual)
            new=install(W@v)
            state=AngularTree(new.tree,{u:{k:v.detach().requires_grad_() for k,v in c.items()} for u,c in new.cores.items()})
        state=canonicalize_angular(state)
        after=float(operator.energy(state).detach())
        if after>before+1e-8:raise RuntimeError("angular sweep increased energy")
        history.append(after)
        if abs(after-before)<=residual_tol:break
    # Audit all fixed-chart tensor gradients at the final normalized state.
    g=torch.autograd.grad(operator.energy(state),state.parameters(),allow_unused=True)
    stationarity=math.sqrt(sum(float(v.norm().square()) for v in g if v is not None))
    return state,dict(history=history,local_residual=max_residual,
                      gradient_residual=stationarity,converged=stationarity<=residual_tol)


class SharedAngularOperator(AngularOperator):
    """Exact sparse tree-operator channel DAG compiled from product terms.
    Each unique (child channel IDs, local factor identity) is contracted
    once per matrix element; repeated complementary subtrees share their
    environments. Coefficients remain live at the root. This is exact
    structural compression, not automatic numerical low-rank fitting.
    """
    def __init__(self,tree,terms=(),*,kinetic_scale=0.,quadrature=32):
        super().__init__(terms,kinetic_scale=kinetic_scale,quadrature=quadrature)
        self.tree=tree;self.channels={t:[] for t in nodes(tree)}
        self.root_terms=[]
        index={t:{} for t in nodes(tree)}
        for term in (ProductAngularTerm({}),*self.terms):
            if set(term.factors)-set(self.channels):raise ValueError("operator outside tree")
            ch={}
            for t in nodes(tree):
                fn=term.factors.get(t)
                left,right=(None,None) if isinstance(t,int) else (ch[t[0]],ch[t[1]])
                key=(left,right,id(fn))
                if key not in index[t]:
                    index[t][key]=len(self.channels[t])
                    self.channels[t].append((left,right,fn))
                ch[t]=index[t][key]
            self.root_terms.append((ch[tree],term.coefficient))
        self.channel_count=sum(map(len,self.channels.values()))

    def matrix_element(self,a,b):
        if a.tree!=self.tree or b.tree!=self.tree:raise ValueError("operator tree mismatch")
        env={}
        for t in nodes(self.tree):
            values=[]
            for l,r,fn in self.channels[t]:
                L=R=None
                if not isinstance(t,int):L,R=env[t[0]][l],env[t[1]][r]
                values.append(_node_transfer(a,b,t,fn,L,R,self.quadrature))
            env[t]=values
        root=env[self.tree];identity=root[self.root_terms[0][0]]
        zero=a.parameters()[0].new_zeros(())
        d=len(leaves(self.tree))
        out=sum((v.squeeze()*casimir(d,k)*self.kinetic_scale for (k,kk),v in identity.items() if k==kk),zero)
        for i,c in self.root_terms[1:]:
            out=out+c*sum((v.squeeze() for v in root[i].values()),zero)
        return out
