"""Exact orbital-mode reduced states from a sparse determinant expansion.

Modes use a fixed fermionic order. Subsystem permutations include the
fermionic parity sign. Entropies depend on orbital partition; a unitary
within an entire subsystem leaves its entropy unchanged.
"""
import torch

def mode_rdm(bits,coefficients,modes,nmodes):
    modes=tuple(sorted(modes));n=len(modes)
    if len(set(modes))!=n or n>10 or any(i<0 or i>=nmodes for i in modes):raise ValueError("invalid subsystem")
    c=torch.as_tensor(coefficients)
    if c.ndim!=1 or len(c)!=len(bits) or not len(c) or len(set(bits))!=len(bits) or any(b<0 or b>=1<<nmodes for b in bits):
        raise ValueError("invalid determinant expansion")
    rest=tuple(i for i in range(nmodes) if i not in modes)
    env={}
    for k,b in enumerate(bits):
        a=sum(((b>>j)&1)<<i for i,j in enumerate(modes))
        e=sum(((b>>j)&1)<<i for i,j in enumerate(rest))
        parity=sum(((b>>i)&1)*((b>>j)&1) for i in rest for j in modes if i<j)%2
        if e not in env:env[e]=c.new_zeros(1<<n)
        env[e][a]=((-1)**parity)*c[k]
    V=torch.stack(list(env.values()),dim=1);D=V@V.mH
    norm=D.trace().real
    if norm<=0:raise ValueError("zero state norm")
    return D/norm

def entropy(D):
    v=torch.linalg.eigvalsh((D+D.mH)/2).clamp_min(0)
    return -(v*v.clamp_min(1e-15).log()).sum()

def orbital_entanglement(bits,coefficients,norb,*,pairs=True):
    """Spatial orbitals have interleaved alpha/beta modes; I=S_i+S_j-S_ij."""
    singles=torch.stack([entropy(mode_rdm(bits,coefficients,(2*i,2*i+1),2*norb)) for i in range(norb)])
    I=singles.new_zeros(norb,norb)
    if pairs:
        for i in range(norb):
            for j in range(i):
                v=singles[i]+singles[j]-entropy(mode_rdm(bits,coefficients,(2*i,2*i+1,2*j,2*j+1),2*norb))
                I[i,j]=I[j,i]=v
    return singles,I

def entanglement_atom_features(singles,mutual,orbital_atoms,natoms):
    """Fixed localized-orbital gauge supervision, not arbitrary orbital invariants."""
    a=torch.as_tensor(orbital_atoms,device=singles.device)
    if a.shape!=singles.shape or mutual.shape!=(len(a),len(a)):raise ValueError("invalid entanglement mapping")
    out=[]
    for i in range(natoms):
        m=a==i;s=singles[m];v=mutual[m]
        out.append(torch.stack((s.sum(),s.square().sum(),v[:,m].sum(),v[:,~m].sum())))
    return torch.stack(out)
