"""Gauge-invariant electronic supervision on atoms and combinatorial cells.

All AO densities must be in an orthonormal basis; AO-to-atom assignment
must be fixed. Observables are invariant to orthogonal rotations within
each atom's AO subspace, not arbitrary mixing between atoms.
"""
import torch

MODALITIES=("electronic","spin","correlation","polarization")
FEATURE_DIM=4

def electronic_cochains(density,ao_atoms,natoms,*,spin_density=None,correlation_density=None,polarizability=None):
    """Four scalar channels per atom for each available modality.

    density is spin-summed 1-RDM (occupation 0..2); optional spin and
    correlation density are in the same orthonormal AO basis.
    Polarizability is an optional atom-local (N,3,3) tensor.
    Returns only available modalities; missing labels are not zeros.
    """
    P=torch.as_tensor(density);a=torch.as_tensor(ao_atoms,device=P.device)
    if P.ndim!=2 or P.shape[0]!=P.shape[1] or a.shape!=(len(P),) or natoms<1 or ((a<0)|(a>=natoms)).any():
        raise ValueError("invalid AO population mapping")
    def summarize(M):
        M=torch.as_tensor(M,device=P.device)
        if M.shape!=P.shape or not torch.isfinite(M).all() or not torch.allclose(M,M.mH,atol=1e-6):
            raise ValueError("finite Hermitian density required")
        out=[]
        for i in range(natoms):
            mask=a==i;B=M[mask][:,mask];cross=M[mask][:,~mask]
            out.append(torch.stack((B.trace().real,B.abs().square().sum(),cross.abs().square().sum(),(B@B@B).trace().real)))
        return torch.stack(out)
    out={"electronic":summarize(P)}
    if spin_density is not None:out["spin"]=summarize(spin_density)
    if correlation_density is not None:out["correlation"]=summarize(correlation_density)
    if polarizability is not None:
        A=torch.as_tensor(polarizability,device=P.device)
        if A.shape!=(natoms,3,3) or not torch.isfinite(A).all():raise ValueError("invalid polarizability")
        out["polarization"]=torch.stack((A.diagonal(dim1=-2,dim2=-1).sum(-1),A.square().sum((-2,-1)),torch.linalg.det(A), (A@A@A).diagonal(dim1=-2,dim2=-1).sum(-1)),dim=-1)
    return out

def cell_cochains(atom_features,cells):
    """Pool invariant atom observations to fixed cells (sum and mean)."""
    return {k:torch.stack([torch.cat((v[list(c)].sum(0),v[list(c)].mean(0))) for c in cells]) if cells else v.new_zeros((0,2*v.shape[-1])) for k,v in atom_features.items()}
