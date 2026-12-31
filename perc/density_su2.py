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
from .density_field import purified_density, restrict, adjoint, operator_inner
from .orbital_ordering import permute_orbitals
from .reduced_spin import reduced_expectation


def _audit_tree(model):
    if sorted(model.order)!=list(range(len(model.sites))) or any(
        s.irreps!=((0,0),(1,1),(2,0)) or not s.fermion for s in model.sites):
        raise ValueError("spatial-orbital SU(2) tree required")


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
    order=tuple(2*i+j for i in model.order for j in range(2))
    inverse=tuple(order.index(i) for i in range(len(order)))
    if inverse!=tuple(range(len(order))):
        result=permute_orbitals(state,range(len(order)),inverse,max_bond=max_bond,
                                tolerance=max(0.,tolerance-error))
        state=result.state
        error+=result.error_bound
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


def native_operator_expectation(model,op,start=0,*,orbital_order=None,
                                reduced=True,max_bond=128,tolerance=1e-10):
    """Native SU(2) contraction for a possibly reordered operator support.

    Pad an MPO in the field chart, then conjugate by graded permutations to
    native tree leaf order. Reduced Wigner--Eckart environments are default.
    The original magnetic implementation remains an independent audit path
    on an ordered tree.
    """
    _audit_tree(model)
    size=2*len(model.sites)
    if not 0<=start<size or start+len(op.cores)>size or any(d!=4 for d in op.shape):
        raise ValueError("invalid spin-orbital operator support")
    eye=torch.eye(2,dtype=op.cores[0].dtype,device=op.cores[0].device).reshape(1,4,1)
    cores=(eye,)*start+op.cores+(eye,)*(size-start-len(op.cores))
    source=tuple(range(size)) if orbital_order is None else tuple(orbital_order)
    if sorted(source)!=list(range(size)):
        raise ValueError("invalid operator orbital order")
    target=tuple(2*i+j for i in model.order for j in range(2))
    order=tuple(source.index(i) for i in target)
    if order!=tuple(range(size)):
        result=permute_orbitals(TensorTrain(cores),range(size),order,operator=True,
                                max_bond=max_bond,tolerance=tolerance)
        cores=result.state.cores
    paired=[]
    for a,b in zip(cores[::2],cores[1::2]):
        l,r=a.shape[0],b.shape[-1]
        p=torch.einsum("aijb,bklc->aikjlc",a.reshape(l,2,2,-1),b.reshape(-1,2,2,r))
        paired.append(p.reshape(l,4,4,r).permute(0,3,1,2))
    if reduced:
        return complex(reduced_expectation(model,paired))
    if target!=tuple(range(size)):
        raise ValueError("magnetic MPO audit requires ordered tree")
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
def sample_su2(field,model,*,refine=False,time=None,orbital_order=None,max_bond=128,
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
    sample=field.sample(state,refine=refine,time=time,orbital_order=orbital_order)
    order=sample.orbital_order or tuple(range(n))
    chart=state if order==tuple(range(n)) else permute_orbitals(
        state,field.sites,order,max_bond=field.permutation_bond,
        tolerance=field.permutation_tolerance).state
    rho=purified_density(chart,field.sites)
    maximum=0.
    for cell in sample.cells:
        marginal=restrict(rho,cell.start,cell.stop)
        for op in field.memory.bases.get(cell.key,()):
            physical=native_operator_expectation(model,adjoint(op),cell.start,orbital_order=order)
            expected=complex(operator_inner(op,marginal))
            maximum=max(maximum,abs(physical-expected))
    # Normalized pure-state trace distance <= 4*unnormalized rounding error.
    # Channels have HS norm one, hence operator norm <= one.
    if maximum>4*(error+sample.permutation_error)+max(tolerance,1e-8):
        raise ValueError("native SU(2) operator audit failed")
    return SU2FieldResult(sample,error,maximum,tuple(model.target))
