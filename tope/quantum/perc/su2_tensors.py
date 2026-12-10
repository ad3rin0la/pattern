"""Native reduced SU(2) MPS tensors, small-system expansion/validation.

Local Fock order: vacuum, beta, alpha, alpha-beta. Bond sectors (N,2J)
with reduced multiplicity indices; magnetic indices reconstructed from
Clebsch-Gordan coefficients. This is not yet a sweep optimizer.
"""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class SpinBlock:
    left: tuple
    right: tuple
    local_n: int
    tensor: torch.Tensor  # (left multiplicity,right multiplicity)

def cg_half(j,m,s,J):
    """<j m; 1/2 s | J,m+s>, all angular momenta doubled."""
    if abs(m)>j or (j-m)%2 or s not in (-1,1) or J not in (j-1,j+1) or J<0 or abs(m+s)>J:
        return 0.
    if J==j+1:return math.sqrt((j+s*m+2)/(2*(j+1)))
    return (-1 if s==1 else 1)*math.sqrt((j-s*m)/(2*(j+1)))

def expand_site(blocks,left_dims,right_dims):
    """Expand reduced intertwiners into explicit magnetic-index tensors."""
    blocks=tuple(blocks)
    if not blocks:raise ValueError("empty SU2 site")
    def indices(dims):
        out={};k=0
        for (n,j),d in sorted(dims.items()):
            if n<0 or j<0 or j>n or (n-j)%2 or d<1:raise ValueError("invalid bond irrep")
            for m in range(-j,j+1,2):
                out[(n,j,m)]=slice(k,k+d);k+=d
        return out,k
    li,nl=indices(left_dims);ri,nr=indices(right_dims)
    out=blocks[0].tensor.new_zeros(nl,4,nr)
    seen=set()
    for b in blocks:
        n,j=b.left;N,J=b.right
        key=(b.left,b.right,b.local_n)
        if key in seen or b.local_n not in (0,1,2) or N!=n+b.local_n or b.left not in left_dims or b.right not in right_dims:
            raise ValueError("invalid reduced block")
        seen.add(key)
        if b.tensor.shape!=(left_dims[b.left],right_dims[b.right]):raise ValueError("invalid multiplicity shape")
        if b.local_n!=1:
            if j!=J:raise ValueError("singlet local sector must preserve spin")
            for m in range(-j,j+1,2):out[li[n,j,m],0 if b.local_n==0 else 3,ri[N,J,m]]=b.tensor
        else:
            if J not in (j-1,j+1):raise ValueError("invalid spin fusion")
            for m in range(-j,j+1,2):
                for s,p in ((-1,1),(1,2)):
                    c=cg_half(j,m,s,J)
                    if c:out[li[n,j,m],p,ri[N,J,m+s]]=c*b.tensor
    return out

def expand_mps(sites,bonds,*,target_m=None,max_sites=12):
    """Return a conventional spatial MPS with a selected final magnetic state."""
    if len(bonds)!=len(sites)+1 or not 1<=len(sites)<=max_sites or bonds[0]!={(0,0):1} or len(bonds[-1])!=1:
        raise ValueError("invalid SU2 boundaries")
    (n,j),d=next(iter(bonds[-1].items()))
    m=j if target_m is None else target_m
    if d!=1 or abs(m)>j or (j-m)%2:raise ValueError("invalid target magnetic state")
    out=[expand_site(b,bonds[i],bonds[i+1]) for i,b in enumerate(sites)]
    idx=(m+j)//2
    out[-1]=out[-1][:,:,idx:idx+1]
    return out

def dense_state(sites,bonds,*,target_m=None,max_sites=8):
    """Tiny reference only; expands the physical Hilbert space explicitly."""
    if len(sites)>max_sites:raise ValueError("dense spin reference cap exceeded")
    mps=expand_mps(sites,bonds,target_m=target_m,max_sites=max_sites)
    x=mps[0][0]
    for a in mps[1:]:x=torch.einsum("...a,apb->...pb",x,a)
    return x.squeeze(-1)
