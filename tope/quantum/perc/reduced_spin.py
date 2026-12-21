"""Wigner--Eckart contraction of general MPOs on native reduced spin trees.

Propagate reduced multiplicity blocks and tensor-operator (rank,component)
labels. State magnetic indices never enter inter-node environments.
Local CG projection and cached Wigner 9j recoupling supply angular factors.
"""
from functools import lru_cache
import math
import torch
from sympy import Rational
from sympy.physics.wigner import wigner_9j
from .compression.spin_tree import cg


@lru_cache(None)
def recoupling(a,b,j,k,l,K,ap,bp,jp):
    """All angular momenta doubled. Reduced element convention has one CG."""
    try:
        w=wigner_9j(*[Rational(v,2) for v in (a,b,j,k,l,K,ap,bp,jp)])
    except ValueError:
        return 0.
    return float(w)*math.sqrt((j+1)*(K+1)*(ap+1)*(bp+1))


def _sections(sectors):
    out={}
    offset=0
    for key,m in sectors.items():
        count=m*(key[1]+1)
        out[key]=slice(offset,offset+count)
        offset+=count
    return out


def _leaf(node,w):
    basis=node.leaf.to(w)
    transformed=torch.einsum("pa,xypq,qb->xyab",basis.conj(),w,basis)
    sections=_sections(node.sectors)
    result={}
    for bra,mb in node.sectors.items():
        for ket,mk in node.sectors.items():
            jb,jk=bra[1],ket[1]
            a=transformed[:,:,sections[bra],sections[ket]].reshape(
                *w.shape[:2],mb,jb+1,mk,jk+1)
            if not bool(a.abs().any()):continue
            for rank in range(abs(jb-jk),jb+jk+1,2):
                g=cg(jk,rank,jb).to(w)
                reduced=torch.einsum("xyaibj,jqi->xyqab",a,g)*(rank+1)/(jb+1)
                if bool(reduced.abs().any()):result[bra,ket,rank]=reduced
    return result


def reduced_contraction(model,cores,*,max_elements=2_000_000):
    """Unnormalized <X|W|X> for a spatial MPO in tree leaf order.

    MPO cores are (left,right,physical bra,physical ket). The native tree
    may have any orbital permutation; the operator must use that same order.
    The bound limits each output/intermediate block, not aggregate work.
    """
    cores=tuple(cores)
    if len(cores)!=len(model.order) or max_elements<1:
        raise ValueError("invalid reduced MPO input")
    if (cores[0].shape[0]!=1 or cores[-1].shape[1]!=1
        or any(c.ndim!=4 or c.shape[2:]!=(model.sites[i].dim,)*2 or
               not torch.isfinite(c).all() for c,i in zip(cores,model.order))
        or any(a.shape[1]!=b.shape[0] for a,b in zip(cores,cores[1:]))):
        raise ValueError("invalid reduced MPO bonds")
    positions={i:j for j,i in enumerate(model.order)}
    dtype=cores[0].dtype
    device=cores[0].device
    for a in cores:dtype=torch.promote_types(dtype,a.dtype)
    for n in model.nodes:
        for a in n.blocks.values():dtype=torch.promote_types(dtype,a.dtype)
    def visit(node):
        if node.leaf is not None:
            return _leaf(node,cores[positions[node.tree]].to(device=device,dtype=dtype))
        left,right=visit(node.left),visit(node.right)
        result={}
        for (ab,ak,k),A in left.items():
            for (bb,bk,l),B in right.items():
                for (la,lb,jb),U in node.blocks.items():
                    if (la,lb)!=(ab,bb):continue
                    for (ra,rb,jk),V in node.blocks.items():
                        if (ra,rb)!=(ak,bk):continue
                        for K in range(abs(k-l),k+l+1,2):
                            if not abs(jb[1]-jk[1])<=K<=jb[1]+jk[1]:continue
                            if (jb[1]+jk[1]+K)%2:continue
                            R=recoupling(ak[1],bk[1],jk[1],k,l,K,ab[1],bb[1],jb[1])
                            if R==0:continue
                            size=A.shape[0]*B.shape[1]*(K+1)*U.shape[-1]*V.shape[-1]
                            if max(size,A.numel(),B.numel())>max_elements:
                                raise ValueError("reduced contraction workspace cap exceeded")
                            g=cg(k,l,K).to(device=device,dtype=dtype)
                            y=R*torch.einsum("xyuab,yzvcd,ace,bdf,uvw->xzwef",
                                A,B,U.to(device=device,dtype=dtype).conj(),
                                V.to(device=device,dtype=dtype),g)
                            key=jb,jk,K
                            result[key]=y if key not in result else result[key]+y
        return result
    root=visit(model.root)
    q,j,m=model.target
    mi=(m+j)//2
    value=torch.zeros((),device=device,dtype=dtype)
    for (bra,ket,K),v in root.items():
        if bra==ket==(q,j) and K%2==0:
            value=value+cg(j,K,j)[mi,K//2,mi].to(v)*v[0,0,K//2,0,0]
    return value


def reduced_expectation(model,cores,**options):
    """Normalized, differentiable expectation using only reduced environments."""
    cores=tuple(cores)
    ident=tuple(torch.eye(model.sites[i].dim,dtype=cores[0].dtype,
                          device=cores[0].device).reshape(1,1,model.sites[i].dim,-1)
                for i in model.order)
    weight=reduced_contraction(model,ident,**options).real
    if not torch.isfinite(weight) or weight<=0:
        raise ValueError("invalid reduced state norm")
    return reduced_contraction(model,cores,**options)/weight


def reduced_sweep(model,cores,*,sweeps=4,tolerance=1e-9,max_local_parameters=128,
                  max_elements=2_000_000):
    """One-node generalized Ritz sweeps in the Wigner--Eckart representation.

    Use the exact local quadratic form of the reduced contraction. Local
    matrices may be dense but are capped, and no magnetic environment or
    global determinant basis is formed. The native real variational
    manifold is retained. Complex Hermitian MPOs are projected onto it.
    """
    if min(sweeps,max_local_parameters,max_elements)<1 or tolerance<=0:
        raise ValueError("invalid reduced sweep controls")
    cores=tuple(cores)
    dtype=model.nodes[0].blocks[next(iter(model.nodes[0].blocks))].dtype
    device=model.nodes[0].blocks[next(iter(model.nodes[0].blocks))].device
    ident=tuple(torch.eye(model.sites[i].dim,dtype=dtype,device=device).reshape(
        1,1,model.sites[i].dim,-1) for i in model.order)

    def objective(w):
        return reduced_contraction(model,w,max_elements=max_elements).real

    history=[float(reduced_expectation(model,cores,max_elements=max_elements).real)]
    for _ in range(sweeps):
        for node in model.nodes:
            blocks=node.blocks
            keys=list(blocks)
            shapes=[blocks[k].shape for k in keys]
            counts=[blocks[k].numel() for k in keys]
            n=sum(counts)
            if n>max_local_parameters:raise ValueError("reduced local Ritz cap exceeded")
            x=torch.cat([blocks[k].reshape(-1) for k in keys]).detach()
            def unpack(v):
                return {k:piece.reshape(shape) for k,piece,shape in
                        zip(keys,v.split(counts),shapes)}
            def form(v,w):
                node.blocks=unpack(v)
                try:return objective(w)
                finally:node.blocks=blocks
            H=torch.autograd.functional.hessian(lambda v:form(v,cores),x)/2
            N=torch.autograd.functional.hessian(lambda v:form(v,ident),x)/2
            H=(H+H.T)/2
            N=(N+N.T)/2
            e,U=torch.linalg.eigh(N)
            keep=e>max(1e-13,float(e[-1])*1e-11)
            if not keep.any():raise ValueError("zero local reduced norm")
            Q=U[:,keep]/torch.sqrt(e[keep])[None,:]
            _,V=torch.linalg.eigh(Q.T@H@Q)
            candidate=unpack((Q@V[:,0]).detach())
            old=float(reduced_expectation(model,cores,max_elements=max_elements).real)
            node.blocks=candidate
            try:
                new=float(reduced_expectation(model,cores,max_elements=max_elements).real)
                if new>old+10*tolerance:node.blocks=blocks
            except Exception:
                node.blocks=blocks
                raise
        value=float(reduced_expectation(model,cores,max_elements=max_elements).real)
        history.append(value)
        if abs(history[-1]-history[-2])<=tolerance:break
    return tuple(history)
