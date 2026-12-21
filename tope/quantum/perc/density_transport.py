"""Orbital gauge links and differentiable moving-frame energy.

Transport is an audited, discrete operation outside the force graph. Forces
differentiate a smooth AO-orthonormal frame and the live energy in that frame.
"""
from dataclasses import dataclass
import math
import torch

from .electron_nuclear import TensorTrain, norm
from .density_field import variational_energy


@dataclass(frozen=True)
class OrbitalLink:
    unitary: torch.Tensor
    subspace_error: float

    @classmethod
    @torch.no_grad()
    def from_overlap(cls, overlap, tolerance=1e-6):
        """Polar factor of C_destination† S_cross C_source.

        Reject changes of the active subspace that cannot be represented by
        a unitary gauge link at the requested tolerance.
        """
        if (overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]
                or not overlap.shape[0] or not torch.isfinite(overlap).all()
                or not math.isfinite(tolerance) or tolerance < 0):
            raise ValueError("finite square orbital overlap required")
        u,s,vh = torch.linalg.svd(overlap)
        error = float((s-1).abs().max())
        if error > tolerance:
            raise ValueError("orbital subspace changed beyond gauge tolerance")
        return cls(u @ vh,error)

    @classmethod
    def spin_scalar(cls,spatial_overlap,tolerance=1e-6):
        """Identical spatial orbital transport for up/down spin partners."""
        link=cls.from_overlap(spatial_overlap,tolerance)
        eye=torch.eye(2,device=link.unitary.device,dtype=link.unitary.dtype)
        return cls(torch.kron(link.unitary.contiguous(),eye),link.subspace_error)


@dataclass(frozen=True)
class TransportResult:
    state: TensorTrain
    error_bound: float
    subspace_error: float


def _gate(u):
    # Basis |00>, |01>, |10>, |11> in the ordered fermionic modes.
    g = u.new_zeros(4,4)
    g[0,0] = 1
    g[2,2],g[2,1],g[1,2],g[1,1] = u[0,0],u[0,1],u[1,0],u[1,1]
    g[3,3] = torch.linalg.det(u)
    return g


def _rotate_pair(state,i,u):
    cores = list(state.cores)
    a,b = cores[i:i+2]
    l,r = a.shape[0],b.shape[-1]
    block = torch.einsum("apb,bqc->apqc",a,b).reshape(l,4,r)
    block = torch.einsum("pq,aqb->apb",_gate(u),block).reshape(l*2,2*r)
    left,s,vh = torch.linalg.svd(block,full_matrices=False)
    cores[i] = left.reshape(l,2,-1)
    cores[i+1] = (s[:,None]*vh).reshape(-1,2,r)
    return TensorTrain(tuple(cores))


@torch.no_grad()
def transport_orbitals(state,sites,link,*,max_bond=128,tolerance=1e-8):
    """Apply the second quantization of a unitary by adjacent Givens gates.

    Electronic sites must be contiguous. Other modes remain spectators.
    The sum of TT-rounding errors bounds state error in exact arithmetic,
    relative to the input norm. Subspace mismatch is reported separately.
    """
    sites = tuple(sites)
    if (not sites or sites != tuple(range(sites[0],sites[0]+len(sites)))
            or sites[0]<0 or sites[-1]>=len(state.cores)
            or any(state.shape[i]!=2 for i in sites)):
        raise ValueError("contiguous binary electronic modes required")
    if max_bond<1 or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid transport controls")
    dtype = torch.promote_types(state.cores[0].dtype,link.unitary.dtype)
    device = state.cores[0].device
    a = link.unitary.to(device=device,dtype=dtype).clone()
    m = len(sites)
    if (a.shape!=(m,m) or not torch.isfinite(a).all()
            or not torch.allclose(a.mH@a,torch.eye(m,device=device,dtype=dtype),
                                 atol=1e-8,rtol=1e-8)):
        raise ValueError("invalid unitary orbital link")
    gates = []
    for j in range(m-1):
        for i in range(m-1,j,-1):
            x,y = a[i-1,j].clone(),a[i,j].clone()
            r = torch.sqrt(x.abs().square()+y.abs().square())
            if float(r)==0:
                continue
            g = torch.stack((torch.stack((x.conj(),y.conj())),
                             torch.stack((-y,x))))/r
            a[i-1:i+1] = g@a[i-1:i+1]
            gates.append((sites[i-1],g.mH))
    # U = G_1† ... G_L† diag(phase). Apply rightmost factor first.
    phase = a.diagonal()/a.diagonal().abs()
    cores = [c.to(dtype) for c in state.cores]
    for j,i in enumerate(sites):
        cores[i] = cores[i]*torch.stack((phase.new_ones(()),phase[j]))[None,:,None]
    rotated = TensorTrain(tuple(cores))
    initial_norm = norm(state)
    if not math.isfinite(initial_norm) or initial_norm<=0:
        raise ValueError("invalid source state")
    error = 0.
    budget = tolerance*initial_norm/max(1,len(gates)+1)
    for i,g in reversed(gates):
        rotated = _rotate_pair(rotated,i,g)
        rotated,tail = rotated.round(max_bond,budget)
        error += tail
    rotated,tail = rotated.round(max_bond,budget)
    error += tail
    if error>tolerance*initial_norm:
        raise ValueError("orbital transport exceeded compression tolerance")
    return TransportResult(rotated,error/initial_norm,link.subspace_error)


def orthonormal_frame(overlap, generator=None):
    """Smooth C=L^{-†} exp(K) with C† S C=I for positive-definite AO S.

    K must be anti-Hermitian. Cholesky avoids arbitrary eigenvector gauges.
    The returned frame remains in the autograd graph.
    """
    if (overlap.ndim!=2 or overlap.shape[0]!=overlap.shape[1] or not overlap.shape[0]
            or not torch.isfinite(overlap).all() or not torch.allclose(overlap,overlap.mH)):
        raise ValueError("finite Hermitian AO overlap required")
    l = torch.linalg.cholesky(overlap)
    eye = torch.eye(l.shape[0],dtype=l.dtype,device=l.device)
    c = torch.linalg.solve_triangular(l.mH,eye,upper=True)
    if generator is not None:
        if generator.shape!=c.shape or not torch.allclose(generator,-generator.mH):
            raise ValueError("anti-Hermitian orbital generator required")
        dtype = torch.promote_types(c.dtype,generator.dtype)
        c = c.to(dtype) @ torch.matrix_exp(generator.to(dtype))
    return c


def moving_frame_force(positions,overlap_builder,state_builder,hamiltonian_builder,
                       nuclear_energy,*,generator_builder=None):
    """Differentiate E(R,C(R),X(R,C(R))) including AO metric/frame response.

    Builders must preserve the graph and supply live Hermitian terms in C.
    Variational state response is included when the supplied builder is
    differentiable; stationary-state forces require a converged state.
    """
    c = orthonormal_frame(overlap_builder(positions),
        None if generator_builder is None else generator_builder(positions))
    state = state_builder(positions,c)
    energy = variational_energy(state,hamiltonian_builder(positions,c),
                                nuclear_energy(positions))
    force, = torch.autograd.grad(energy,positions,create_graph=True)
    return energy,-force,c
