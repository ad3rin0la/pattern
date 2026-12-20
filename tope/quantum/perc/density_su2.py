"""Bridge the native SU(2) reduced spin tree and the electronic density field.

The spin tree remains authoritative. Export a capped TT without a global
configuration array and audit field operators against native tree contractions.
The native solver expands local magnetic CG factors, not a fully reduced
Wigner-Eckart MPO contraction. This bridge inherits its real CPU restriction.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import math
import torch

from .electron_nuclear import TensorTrain, inner, norm, scale
from .density_field import purified_density, restrict, adjoint


def _audit_tree(model):
    if tuple(model.order)!=tuple(range(len(model.sites))) or any(
        s.irreps!=((0,0),(1,1),(2,0)) or not s.fermion for s in model.sites):
        raise ValueError("ordered spatial-orbital SU(2) tree required")


@torch.no_grad()
def spin_tree_train(model,*,max_bond=128,max_elements=2_000_000,tolerance=1e-10):
    """Convert reduced tree cores through open-boundary trains.

    Carry the left subtree's output index through the right subtree and
    fuse at its last core. Cap local workspace and audit final TT rounding.
    """
    _audit_tree(model)
    if min(max_bond,max_elements)<1 or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid SU(2) export controls")
    def visit(node):
        if node.leaf is not None:
            return [node.leaf.unsqueeze(0)]
        left,right=visit(node.left),visit(node.right)
        fusion=model._core(node)
        dl,dr,dp=fusion.shape
        if left[-1].shape[-1]!=dl or right[-1].shape[-1]!=dr:
            raise ValueError("inconsistent spin-tree bonds")
        extended=[]
        for a in right[:-1]:
            if a.numel()*dl*dl>max_elements:
                raise ValueError("SU(2) export workspace cap exceeded")
            eye=torch.eye(dl,dtype=a.dtype,device=a.device)
            extended.append(torch.einsum("ij,apb->iapjb",eye,a).reshape(
                dl*a.shape[0],a.shape[1],dl*a.shape[2]))
        a=right[-1]
        if dl*a.shape[0]*a.shape[1]*dp>max_elements:
            raise ValueError("SU(2) export workspace cap exceeded")
        extended.append(torch.einsum("apb,ibk->iapk",a,fusion).reshape(
            dl*a.shape[0],a.shape[1],dp))
        return left+extended
    spatial=visit(model.root)
    # Spatial basis |00>,|01>,|10>,|11> = |0>,|down>,|up>,|up down>.
    cores=[]
    for a in spatial:
        l,d,r=a.shape
        if a.numel()>max_elements:
            raise ValueError("SU(2) export workspace cap exceeded")
        u,s,vh=torch.linalg.svd(a.reshape(l*2,2*r),full_matrices=False)
        cores.extend((u.reshape(l,2,-1),(s[:,None]*vh).reshape(-1,2,r)))
    state=TensorTrain(tuple(cores))
    weight=norm(state)
    if not math.isfinite(weight) or weight<=0:
        raise ValueError("invalid SU(2) state norm")
    state=scale(state,1/weight)
    state,error=state.round(max_bond,tolerance)
    if error>tolerance:
        raise ValueError("SU(2) export exceeds requested error")
    return state,error


def _real_mpo(cores,imaginary):
    """Exact realification of a complex operator train, retaining global phase."""
    out=[]
    for i,a in enumerate(cores):
        real=a.real
        imag=a.imag if a.is_complex() else torch.zeros_like(real)
        top=torch.cat((real,imag),1)
        bottom=torch.cat((-imag,real),1)
        core=top if i==0 else torch.cat((top,bottom),0)
        if i==len(cores)-1:
            r=a.shape[1]
            core=core[:,r:] if imaginary else core[:,:r]
        out.append(core.contiguous())
    return SimpleNamespace(cores=tuple(out))


def native_operator_expectation(model,op,start=0):
    """Contract a vectorized spin-orbital operator with native SU(2) environments.

    The contiguous operator support is padded with identities and grouped into
    spatial orbitals. Complex operators use two real MPO contractions.
    """
    _audit_tree(model)
    size=2*len(model.sites)
    if not 0<=start<size or start+len(op.cores)>size or any(d!=4 for d in op.shape):
        raise ValueError("invalid spin-orbital operator support")
    eye=torch.eye(2,dtype=op.cores[0].dtype,device=op.cores[0].device).reshape(1,4,1)
    cores=(eye,)*start+op.cores+(eye,)*(size-start-len(op.cores))
    paired=[]
    for a,b in zip(cores[::2],cores[1::2]):
        l,r=a.shape[0],b.shape[-1]
        p=torch.einsum("aijb,bklc->aikjlc",a.reshape(l,2,2,-1),b.reshape(-1,2,2,r))
        paired.append(p.reshape(l,4,4,r).permute(0,3,1,2))
    real=model.expectation(_real_mpo(paired,False))
    imag=model.expectation(_real_mpo(paired,True))
    return complex(real,imag)


@dataclass(frozen=True)
class SU2FieldResult:
    sample: object
    export_error: float
    channel_error: float
    target: tuple


@torch.no_grad()
def sample_su2(field,model,*,refine=False,time=None,max_bond=128,
               max_elements=2_000_000,tolerance=1e-10):
    """Read a symmetry-protected native spin state through shared field memory."""
    _audit_tree(model)
    n=2*len(model.sites)
    if field.sites!=tuple(range(n)) or field.targets[0]!=model.target[0]:
        raise ValueError("SU(2) field/particle chart mismatch")
    if len(field.charges)>1 and (field.charges[1]!=(1,-1)*(n//2)
            or field.targets[1]!=model.target[2]):
        raise ValueError("SU(2) field spin projection mismatch")
    state,error=spin_tree_train(model,max_bond=max_bond,max_elements=max_elements,
                               tolerance=tolerance)
    sample=field.sample(state,refine=refine,time=time)
    rho=purified_density(state,field.sites)
    maximum=0.
    for cell in sample.cells:
        marginal=restrict(rho,cell.start,cell.stop)
        for op in field.memory.bases.get(cell.key,()):
            physical=native_operator_expectation(model,adjoint(op),cell.start)
            expected=complex(inner(op,marginal))
            maximum=max(maximum,abs(physical-expected))
    # Normalized pure-state trace distance <= 4*unnormalized rounding error.
    # Channels have HS norm one, hence operator norm <= one.
    if maximum>4*error+max(tolerance,1e-8):
        raise ValueError("native SU(2) operator audit failed")
    return SU2FieldResult(sample,error,maximum,tuple(model.target))
