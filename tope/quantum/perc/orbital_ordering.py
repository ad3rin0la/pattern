"""Graded permutations and correlation-driven ordering of arbitrary orbitals."""
from dataclasses import dataclass
import math
import torch
from .electron_nuclear import TensorTrain, norm


@dataclass(frozen=True)
class PermutationResult:
    state: TensorTrain
    order: tuple
    error_bound: float


def _swap(state,i,graded,operator=False,differentiable=False,max_bond=128):
    """Exact local transposition, including double-occupation parity.

    For vectorized MPOs apply the permutation to ket and bra independently.
    Spectator swaps are ordinary dimension-changing transpositions.
    """
    cores=list(state.cores)
    a,b=cores[i:i+2]
    l,d,_=a.shape
    _,e,r=b.shape
    x=torch.einsum("apb,bqc->apqc",a,b)
    if graded:
        if operator:
            p=torch.arange(4,device=x.device)
            sign=(-1)**((p[:,None]//2)*(p[None,:]//2)+(p[:,None]%2)*(p[None,:]%2))
        else:
            sign=x.new_tensor([[1,1],[1,-1]])
        x=x*sign.to(x)[None,:,:,None]
    x=x.permute(0,2,1,3).reshape(l*e,d*r)
    if differentiable:
        # Exact linear splitting avoids SVD gauge derivatives. Reject before
        # allocating a bond beyond the permitted differentiable workspace.
        k=min(x.shape)
        if k>max_bond:
            raise ValueError("differentiable permutation bond cap exceeded")
        identity=torch.eye(k,dtype=x.dtype,device=x.device)
        u,vh=(identity,x) if x.shape[0]<=x.shape[1] else (x,identity)
        cores[i]=u.reshape(l,e,k)
        cores[i+1]=vh.reshape(k,d,r)
    else:
        u,s,vh=torch.linalg.svd(x,full_matrices=False)
        cores[i]=u.reshape(l,e,-1)
        cores[i+1]=(s[:,None]*vh).reshape(-1,d,r)
    return TensorTrain(tuple(cores))


def permute_orbitals(state,sites,order,*,max_bond=128,tolerance=1e-10,operator=False,differentiable=False):
    """Move any permutation of labeled orbitals into the original site slots.

    order[new_position] = old orbital label. Non-electronic spectators
    retain their original positions, dimensions and relative order.
    Adjacent FSWAPs handle fermionic signs; TT rounding is audited.
    """
    if not differentiable and torch.is_grad_enabled():
        with torch.no_grad():
            return permute_orbitals(state,sites,order,max_bond=max_bond,
                                    tolerance=tolerance,operator=operator)
    sites,order=tuple(sites),tuple(order)
    m=len(sites)
    if (not m or sites!=tuple(sorted(set(sites))) or min(sites)<0
        or max(sites)>=len(state.cores) or sorted(order)!=list(range(m))
        or any(state.shape[i]!=(4 if operator else 2) for i in sites)
        or max_bond<1 or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError("invalid orbital permutation controls")
    labels=[("s",i) for i in range(len(state.cores))]
    for j,i in enumerate(sites):labels[i]=("e",j)
    target=labels.copy()
    for i,j in zip(sites,order):target[i]=("e",j)
    swaps=[]
    for i,label in enumerate(target):
        j=labels.index(label)
        while j>i:
            swaps.append((j-1,labels[j-1][0]==labels[j][0]=="e"))
            labels[j-1],labels[j]=labels[j],labels[j-1]
            j-=1
    weight=norm(state)
    if not math.isfinite(weight) or weight<=0:
        raise ValueError("invalid permutation input norm")
    error=0.
    budget=weight*tolerance/max(1,len(swaps))
    out=state
    for i,graded in swaps:
        out=_swap(out,i,graded,operator,differentiable,max_bond)
        if not differentiable:
            out,tail=out.round(max_bond,budget)
            error+=tail
    if error>weight*tolerance:
        raise ValueError("orbital permutation exceeds rounding tolerance")
    return PermutationResult(out,order,error/weight)


def ordering_cost(affinity,order):
    """Weighted linear arrangement cost, with no distance cutoff."""
    ids=torch.as_tensor(order,device=affinity.device)
    a=affinity[ids[:,None],ids[None,:]]
    x=torch.arange(len(order),device=a.device,dtype=a.dtype)
    return float((a*(x[:,None]-x[None,:]).abs()).sum()/2)


@torch.no_grad()
def correlation_order(affinity,initial=None,sweeps=3):
    """Spectral seriation plus unrestricted pair-swap local search.

    All permutations are admissible. The heuristic is not a global optimizer.
    """
    if (affinity.ndim!=2 or affinity.shape[0]!=affinity.shape[1]
        or not affinity.shape[0] or not torch.isfinite(affinity).all()
        or (affinity<0).any() or not torch.allclose(affinity,affinity.T)
        or sweeps<0):
        raise ValueError("finite symmetric nonnegative affinity required")
    n=len(affinity)
    initial=tuple(range(n)) if initial is None else tuple(initial)
    if sorted(initial)!=list(range(n)):
        raise ValueError("invalid initial ordering")
    if n==1:return initial
    lap=torch.diag(affinity.sum(1))-affinity
    _,v=torch.linalg.eigh(lap)
    trial=tuple(torch.argsort(v[:,1]).tolist())
    order=min((initial,trial,trial[::-1]),key=lambda x:ordering_cost(affinity,x))
    for _ in range(sweeps):
        cost=ordering_cost(affinity,order)
        best=order
        for i in range(n):
            for j in range(i+1,n):
                t=list(order);t[i],t[j]=t[j],t[i]
                c=ordering_cost(affinity,t)
                if c<cost-1e-12:cost,best=c,tuple(t)
        if best==order:break
        order=best
    return order
