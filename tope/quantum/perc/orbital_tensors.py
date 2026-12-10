"""Complex orbital-gauge-covariant density and pair tensors.

P[p,q]=<a_q^+ a_p>, G[p,r,q,s]=<a_q^+ a_s^+ a_r a_p>.
Spin-free spatial densities sum spin indices. In a transformed basis
C'=CU, P'=U^H P U, G'=(U x U)^H G (U x U).
"""
import torch
from torch import nn

def rotate_density(P,U):
    return U.mH@P@U

def rotate_pair(G,U):
    n=len(U)
    if G.shape!=(n,)*4:raise ValueError("invalid pair tensor")
    return torch.einsum("pa,rb,prqs,qc,sd->abcd",U.conj(),U.conj(),G,U,U)

def pair_partial_trace(G):
    return torch.einsum("prqr->pq",G)

def pair_energy(V,G):
    n=G.shape[0]
    return torch.trace(V.reshape(n*n,n*n)@G.reshape(n*n,n*n)).real

class OrbitalGaugeLayer(nn.Module):
    """Equivariant polynomial maps on one- and two-particle spaces.

    Scalar learned coefficients are invariant; no arbitrary matrix of
    trainable orbital indices. O(n^4) storage, dense pair products capped.
    """
    def __init__(self,max_orbitals=16):
        super().__init__();self.max_orbitals=max_orbitals
        self.one=nn.Parameter(torch.tensor([1.,0.,0.]))
        self.two=nn.Parameter(torch.tensor([1.,0.,0.]))
    def forward(self,P,G):
        n=len(P)
        if P.shape!=(n,n) or G.shape!=(n,)*4 or n>self.max_orbitals:raise ValueError("orbital tensor cap or shape")
        if not torch.allclose(P,P.mH,atol=1e-6):raise ValueError("Hermitian density required")
        Q=G.reshape(n*n,n*n)
        if not torch.allclose(Q,Q.mH,atol=1e-6):raise ValueError("Hermitian pair density required")
        P2=P@P
        contraction=pair_partial_trace(G)
        A=self.one[0]*P+self.one[1]*P2+self.one[2]*contraction
        # Lift P to pair space, then equivariant anticommutator.
        I=torch.eye(n,dtype=P.dtype,device=P.device)
        L=torch.kron(P.contiguous(),I)+torch.kron(I,P.contiguous())
        B=self.two[0]*Q+self.two[1]*(L@Q+Q@L)/2+self.two[2]*(Q@Q)
        return A,B.reshape((n,)*4)

def orbital_tensor_loss(pred,target):
    """Gauge-invariant squared Frobenius error in a shared orbital frame."""
    P,G=pred;Q,H=target
    if P.shape!=Q.shape or G.shape!=H.shape:raise ValueError("different orbital frames")
    return (P-Q).abs().square().mean()+(G-H).abs().square().mean()

def pair_atom_features(G,ao_atoms,natoms):
    """Explicit pair-RDM block contractions invariant to atom-local gauges."""
    n=len(ao_atoms);a=torch.as_tensor(ao_atoms,device=G.device)
    if G.shape!=(n,)*4:raise ValueError("invalid pair atom features")
    Q=G.reshape(n*n,n*n);d=Q.diagonal().real.reshape(n,n);P=pair_partial_trace(G)
    out=[]
    for i in range(natoms):
        m=a==i;pair=(m[:,None]|m[None,:]).flatten()
        both=(m[:,None]&m[None,:]).flatten()
        out.append(torch.stack((d[m].sum(),d[m][:,m].sum(),Q[pair].abs().square().sum(),Q[both][:,both].abs().square().sum())))
    return torch.stack(out)
