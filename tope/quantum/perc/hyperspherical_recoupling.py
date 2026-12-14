"""Local SO(d) harmonic recoupling, without global collocation.

For three orthogonal subspaces A,B,C with fixed child degrees, the
multiplicity space for K=Ka+Kb+Kc+2n has dimension n+1. The Racah-like
change of coupling order is an integral of two finite Jacobi polynomials
against a Dirichlet measure. Tensor ranks are handled separately.
"""
import math
from functools import lru_cache
import torch
from scipy.special import roots_jacobi,betaln
from .hyperspherical import _radial_coupling,_coupling_coeffs,leaves
from .hyperspherical_tree import AngularTree


def _beta(da,db,order):
    x,w=roots_jacobi(order,db-1,da-1)
    return torch.tensor((x+1)/2,dtype=torch.double),torch.tensor(w/w.sum(),dtype=torch.double)


@lru_cache(maxsize=1024)
def _association(da,db,dc,ka,kb,kc,n):
    """Analytic finite-sector F move via polynomial-exact Gauss-Jacobi
    integration. Shift the Dirichlet exponents by fixed child degrees;
    the remaining integrand is a polynomial of degree <= 2n per variable.
    No sampling, global basis, or least squares.
    Matrix rows ((A B) C), columns (A (B C)).
    """
    if min(da,db,dc)<1 or min(ka,kb,kc,n)<0:raise ValueError("invalid sector")
    a,b,c=da/2,db/2,dc/2
    p,q,r=a+ka,b+kb,c+kc
    u,wu=_beta(p+q,r,n+1)
    v,wv=_beta(p,q,n+1)
    x=(u[:,None]*v[None,:]).flatten()
    y=(u[:,None]*(1-v[None,:])).flatten()
    z=((1-u[:,None])*torch.ones_like(v)[None,:]).flatten()
    weights=(wu[:,None]*wv[None,:]).flatten()
    logratio=betaln(p,q)+betaln(p+q,r)-betaln(a,b)-betaln(a+b,c)
    L=[];R=[]
    for j in range(n+1):
        kab=ka+kb+2*j
        kbc=kb+kc+2*j
        L.append(_radial_coupling(x,y,da,db,ka,kb,j)*
                 _radial_coupling(x+y,z,da+db,dc,kab,kc,n-j))
        R.append(_radial_coupling(y,z,db,dc,kb,kc,j)*
                 _radial_coupling(x,y+z,da,db+dc,ka,kbc,n-j))
    F=torch.stack(L,1).mT@(weights[:,None]*torch.stack(R,1))*math.exp(logratio)
    I=torch.eye(n+1,dtype=F.dtype)
    if max((F.mT@F-I).norm(),(F@F.mT-I).norm())>1e-8:
        raise RuntimeError("local polynomial recoupling accuracy failed; lower degree or use higher precision")
    return F


def association(da,db,dc,ka,kb,kc,n,*,like=None):
    F=_association(da,db,dc,ka,kb,kc,n)
    return F.clone() if like is None else F.to(like)


def planar_rotation(k,angle,*,like=None):
    """SO(2) block in real Cartesian Jacobi harmonic convention, evaluated
    analytically at two angles. K>0 has two states. For x' = Q x,
    return D such that Y(x')=Y(x)D, with standard CCW Q.
    """
    from .hyperspherical import evaluate,harmonic_labels
    t=(0,1);labels=tuple(harmonic_labels(t,k))
    if k<0:raise ValueError("invalid degree")
    theta=torch.as_tensor(angle)
    if not theta.is_floating_point():theta=theta.double()
    if like is not None:theta=theta.to(like.real)
    if k==0:return theta.new_ones((1,1))
    # Values at phi=0 and pi/(2k) determine the two Fourier amplitudes.
    phi=theta.new_tensor([0.,math.pi/(2*k)])
    def vals(p):return evaluate(torch.stack([p.cos(),p.sin()],-1),t,labels)
    return torch.linalg.solve(vals(phi),vals(phi+theta))


def reassociate_at(state,t,*,rank=None):
    """((A B) C) -> (A (B C)) for a compressed angular state.
    Merge only two local tensors, use analytic F blocks, then split by
    Kbc. Full rank is exact; truncated rank reports local discarded norm
    and actual global norm of error via norm preservation only if the
    input external bases were isometric (not assumed here).
    Returns new tree and local discarded Frobenius norm.
    """
    if t not in state.cores:raise ValueError("subtree absent")
    if isinstance(t,int) or isinstance(t[0],int):raise ValueError("left-associated root required")
    ab,C=t;A,B=ab;bc=(B,C);new=(A,bc)
    if rank is not None and rank<1:raise ValueError("positive rank required")
    proto=state.parameters()[0];merged={}
    for (ka,kb,kab),L in state.cores[ab].items():
        for (kab2,kc,K),R in state.cores[t].items():
            if kab!=kab2:continue
            n=(K-ka-kb-kc)//2;j=(kab-ka-kb)//2
            F=association(len(leaves(A)),len(leaves(B)),len(leaves(C)),ka,kb,kc,n,like=proto)
            v=torch.einsum("abi,icr->abcr",L,R)
            for l in range(n+1):
                kbc=kb+kc+2*l;key=(ka,kb,kc,kbc,K)
                merged[key]=merged.get(key,0)+F[j,l]*v
    # Sector matrix: row (kb,kc,rb,rc), col (ka,K,ra,rroot).
    child={};parent={};discard=proto.real.new_zeros(())
    for kbc in sorted({key[3] for key in merged}):
        keys=[key for key in merged if key[3]==kbc]
        rowkeys=sorted({(k[1],k[2]) for k in keys})
        colkeys=sorted({(k[0],k[4]) for k in keys})
        rs={p:state.ranks[B][p[0]]*state.ranks[C][p[1]] for p in rowkeys}
        cs={p:state.ranks[A][p[0]]*state.ranks[t][p[1]] for p in colkeys}
        rows=[]
        for kb,kc in rowkeys:
            row=[]
            for ka,K in colkeys:
                v=merged.get((ka,kb,kc,kbc,K))
                if v is None:v=proto.new_zeros((state.ranks[A][ka],state.ranks[B][kb],state.ranks[C][kc],state.ranks[t][K]))
                row.append(v.permute(1,2,0,3).reshape(rs[kb,kc],cs[ka,K]))
            rows.append(torch.cat(row,1))
        M=torch.cat(rows,0)
        if rank is None:
            # Exact differentiable split using identity on the smaller
            # side. No singular-vector derivatives or arbitrary gauge.
            keep=min(M.shape)
            if M.shape[0]<=M.shape[1]:
                U=torch.eye(keep,dtype=M.dtype,device=M.device);V=M
            else:
                U=M;V=torch.eye(keep,dtype=M.dtype,device=M.device)
        else:
            U,s,Vh=torch.linalg.svd(M,full_matrices=False)
            keep=min(rank,len(s))
            discard=discard+s[keep:].square().sum()
            V=s[:keep,None]*Vh[:keep]
        off=0
        for kb,kc in rowkeys:
            size=rs[kb,kc]
            child[kb,kc,kbc]=U[off:off+size,:keep].reshape(state.ranks[B][kb],state.ranks[C][kc],keep)
            off+=size
        off=0
        for ka,K in colkeys:
            size=cs[ka,K]
            parent[ka,kbc,K]=V[:,off:off+size].mT.reshape(state.ranks[A][ka],state.ranks[t][K],keep).permute(0,2,1).contiguous()
            off+=size
    cores={k:v for k,v in state.cores.items() if k not in (ab,t)}
    cores[bc]=child;cores[new]=parent
    return _replace_subtree(state,t,new,cores),discard.sqrt()


def _replace_subtree(state,old,new,cores):
    """Rename ancestor node keys after a local topology change."""
    def walk(t):
        if t==old:return new
        if isinstance(t,int):return t
        v=(walk(t[0]),walk(t[1]))
        if v!=t:cores[v]=cores.pop(t)
        return v
    tree=walk(state.tree)
    return AngularTree(tree,cores)


def reassociate_root(state,*,rank=None):
    return reassociate_at(state,state.tree,rank=rank)


def swap_at(state,t):
    """Exact exchange of children; Jacobi polynomial contributes (-1)^n."""
    if isinstance(t,int) or t not in state.cores:raise ValueError("internal node required")
    a,b=t;new=(b,a)
    cores=dict(state.cores)
    cores[new]={(kb,ka,K):v.transpose(0,1)*((-1)**((K-ka-kb)//2))
                for (ka,kb,K),v in cores.pop(t).items()}
    return _replace_subtree(state,t,new,cores)


def _inverse_association(state,t):
    """(A,(B,C)) -> ((A,B),C) using swaps and the forward F move."""
    A,bc=t;B,C=bc
    state=swap_at(state,t)
    state=swap_at(state,bc)
    state,_=reassociate_at(state,((C,B),A))
    state=swap_at(state,(B,A))
    state=swap_at(state,(C,(A,B)))
    return state


def _expose(state,t,leaf,history):
    """Bring leaf to left child of subtree; record reversible exact moves."""
    if isinstance(t,int):
        if t!=leaf:raise ValueError("leaf outside subtree")
        return state,t
    a,b=t
    if leaf in leaves(b):
        state=swap_at(state,t);t=(b,a);a,b=t
        history.append(("swap",t))
    if leaf==a:return state,t
    state,a_new=_expose(state,a,leaf,history)
    t=(a_new,b)
    state,_=reassociate_at(state,t)
    new=(leaf,(a_new[1],b))
    history.append(("inverse",new))
    return state,new


def _rotate_siblings(state,t,angle):
    """Apply analytic SO(2) action to a pair of Cartesian leaf axes.
    Leaf scalars are absorbed exactly; missing parity channels are added.
    """
    from .hyperspherical import harmonic_labels
    i,j=t
    if not isinstance(i,int) or not isinstance(j,int):
        raise ValueError("Cartesian leaf siblings required")
    proto=state.parameters()[0]
    if any(v.numel()!=1 for u in (i,j) for v in state.cores[u].values()):
        raise ValueError("canonical Cartesian leaf ranks required")
    cores=dict(state.cores);rot={}
    for K,r in state.ranks[t].items():
        labels=tuple(harmonic_labels((0,1),K))
        rows=[]
        for a,b,n in labels:
            v=state.cores[t].get((a,b,K))
            if v is None:rows.append(proto.new_zeros(r))
            else:rows.append(v.reshape(r)*state.cores[i][a].reshape(())*state.cores[j][b].reshape(()))
        M=planar_rotation(K,angle,like=proto).to(proto)
        V=M@torch.stack(rows)
        for k,(a,b,n) in enumerate(labels):rot[a,b,K]=V[k].reshape(1,1,r)
    cores[i]={k:proto.new_ones(1) for k in (0,1)}
    cores[j]={k:proto.new_ones(1) for k in (0,1)}
    cores[t]=rot
    return AngularTree(state.tree,cores)


def rotate_plane(state,i,j,angle):
    """General Cartesian Givens action on a compressed harmonic tree:
    exact F moves bring i,j together, an analytic SO(2) block rotates them,
    then inverse F moves restore original topology. No global sector
    enumeration. Intermediate ranks can grow; no unreported truncation.
    Returns coefficients for f(Q x), with Q standard CCW in plane (i,j).
    """
    if i==j or i not in leaves(state.tree) or j not in leaves(state.tree):
        raise ValueError("invalid plane")
    if any(r!=1 for u in leaves(state.tree) for r in state.ranks[u].values()):
        raise ValueError("canonical Cartesian leaf ranks required")
    history=[]
    state,t=_expose(state,state.tree,i,history)
    a,b=t
    if b!=j:
        state,b=_expose(state,b,j,history)
        t=(i,b);state=_inverse_association(state,t)
        t=((i,j),b[1]);history.append(("forward",t))
    pair=(i,j)
    state=_rotate_siblings(state,pair,angle)
    for kind,t in reversed(history):
        if kind=="swap":state=swap_at(state,t)
        elif kind=="inverse":state=_inverse_association(state,t)
        else:state,_=reassociate_at(state,t)
    return state
