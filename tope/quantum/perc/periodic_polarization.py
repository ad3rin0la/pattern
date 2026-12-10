"""Dense periodic variational polarizable reference (atomic units).

Tin-foil 3D Ewald point charges; induced dipoles from Ewald derivatives.
QM callback owns QM internal/periodic QM and QM/MM terms, including
coupling to dipoles, but NOT MM/MM or dipole self cost.
"""
from itertools import product
import math
import torch

def ewald_charge_energy(R,q,cell,*,eta=.3,real_shell=3,reciprocal_shell=5):
    """Reference Ewald sum, neutralizing background for nonneutral subsets.

    Row lattice vectors; unwrapped or consistently imaged coordinates.
    Fixed integer shell counts must be converged independently.
    """
    R=torch.as_tensor(R,dtype=torch.float64);q=torch.as_tensor(q,dtype=R.dtype,device=R.device)
    A=torch.as_tensor(cell,dtype=R.dtype,device=R.device)
    if R.shape!=(len(q),3) or A.shape!=(3,3) or eta<=0 or min(real_shell,reciprocal_shell)<1:
        raise ValueError("invalid Ewald inputs")
    vol=torch.linalg.det(A).abs()
    if vol<1e-12:raise ValueError("singular cell")
    n=len(R);eye=torch.eye(n,dtype=torch.bool,device=R.device)
    # Wrap before real sum. Geometry derivatives are local to image chart.
    frac=R@torch.linalg.inv(A);R=(frac-frac.floor().detach())@A
    d=R[:,None]-R[None,:];qq=q[:,None]*q[None,:];real=R.sum()*0
    for t in product(range(-real_shell,real_shell+1),repeat=3):
        v=d+R.new_tensor(t)@A
        zero=(t==(0,0,0))
        # Avoid differentiating a norm at a zero self displacement.
        if zero:v=v+eye[...,None]*R.new_tensor([1.,0.,0.])
        r=v.norm(dim=-1)
        if (r<1e-12).any():raise ValueError("coincident periodic sites")
        w=torch.special.erfc(eta*r)/r
        if zero:w=w.masked_fill(eye,0.)
        real+=.5*(qq*w).sum()
    hs=[t for t in product(range(-reciprocal_shell,reciprocal_shell+1),repeat=3) if t!=(0,0,0)]
    G=2*math.pi*R.new_tensor(hs)@torch.linalg.inv(A).T
    g2=G.square().sum(-1);phase=R@G.T
    rho2=(q@phase.cos()).square()+(q@phase.sin()).square()
    recip=2*math.pi/vol*(torch.exp(-g2/(4*eta**2))*rho2/g2).sum()
    return real+recip-eta/math.sqrt(math.pi)*q.square().sum()-math.pi*q.sum().square()/(2*eta**2*vol)

def periodic_dipole_kernel(R,cell,*,eta=.3,real_shell=3,reciprocal_shell=5,create_graph=False):
    """Return Ewald Green-function gradients and Hessians for site pairs.

    D[i,j] = grad_{r_i-r_j} G, T[i,j] = Hessian G.
    Diagonal includes periodic images and regularized self (not 1/r).
    """
    R=torch.as_tensor(R,dtype=torch.float64);A=torch.as_tensor(cell,dtype=R.dtype)
    if R.ndim!=2 or R.shape[1]!=3 or A.shape!=(3,3) or eta<=0 or min(real_shell,reciprocal_shell)<1:
        raise ValueError("invalid dipole kernel geometry")
    vol=torch.linalg.det(A).abs()
    if vol<1e-12:raise ValueError("singular cell")
    inv=torch.linalg.inv(A)
    ts=torch.tensor(list(product(range(-real_shell,real_shell+1),repeat=3)),dtype=R.dtype)@A
    hs=torch.tensor([t for t in product(range(-reciprocal_shell,reciprocal_shell+1),repeat=3) if t!=(0,0,0)],dtype=R.dtype)
    G=2*math.pi*hs@inv.T;g2=G.square().sum(-1)
    w=4*math.pi/vol*torch.exp(-g2/(4*eta**2))/g2
    n=len(R);D=R.new_zeros(n,n,3);T=R.new_zeros(n,n,3,3)
    eye=torch.eye(3,dtype=R.dtype)
    for i in range(n):
        for j in range(i+1):
            d=R[i]-R[j];f=d@inv;d=(f-f.round())@A
            shifts=ts if i!=j else ts[ts.norm(dim=-1)>1e-12]
            def green(x):
                r=(x+shifts).norm(dim=-1)
                return (torch.special.erfc(eta*r)/r).sum()+(w*torch.cos(G@x)).sum()
            if i!=j and (d+shifts).norm(dim=-1).min()<1e-12:raise ValueError("coincident periodic sites")
            grad=torch.autograd.functional.jacobian(green,d,create_graph=create_graph)
            hess=torch.autograd.functional.hessian(green,d,create_graph=create_graph)
            if i==j:
                # erfc(eta*r)/r - 1/r = -2eta/sqrt(pi)+2eta^3*r^2/(3sqrt(pi))
                hess=hess+4*eta**3/(3*math.sqrt(math.pi))*eye
                grad=torch.zeros_like(grad)
            D[i,j]=grad;D[j,i]=-grad;T[i,j]=T[j,i]=hess
    return D,T

def polarizable_periodic(R,q,alpha,cell,qm_solve,*,eta=.3,real_shell=3,
                         reciprocal_shell=5,tolerance=1e-8,max_iter=100,damping=.5):
    """Self-consistent induced dipoles and electronic field (dense reference).

    qm_solve(mu) returns (QM energy including -mu*E_QM, E_QM).
    The callback must solve its electronic state at every mu and use the
    same Ewald boundary convention; field = -partial E_QM/partial mu.
    q are fixed MM charges, alpha positive isotropic MM polarizabilities.
    No short-range damping, no force-field exclusions, no analytic forces.
    """
    R=torch.as_tensor(R,dtype=torch.float64);q=torch.as_tensor(q,dtype=R.dtype)
    a=torch.as_tensor(alpha,dtype=R.dtype);n=len(R)
    if q.shape!=(n,) or a.shape!=(n,) or not n or (a<=0).any() or not 0<=damping<1:
        raise ValueError("invalid polarization inputs")
    kw=dict(eta=eta,real_shell=real_shell,reciprocal_shell=reciprocal_shell)
    D,T=periodic_dipole_kernel(R,cell,**kw)
    H=torch.diag(a.repeat_interleave(3).reciprocal())-T.permute(0,2,1,3).reshape(3*n,3*n)
    if torch.linalg.eigvalsh(H).min()<=1e-10:raise ValueError("polarization catastrophe")
    field=-torch.einsum("ija,j->ia",D,q)
    perm=ewald_charge_energy(R,q,cell,**kw)
    mu=torch.linalg.solve(H,field.flatten()).reshape(n,3)
    for it in range(1,max_iter+1):
        e,ef=qm_solve(mu)
        ef=torch.as_tensor(ef,dtype=R.dtype)
        if ef.shape!=mu.shape or not torch.isfinite(ef).all() or not math.isfinite(float(e)):
            raise ValueError("invalid QM energy/field")
        res=H@mu.flatten()-(field+ef).flatten()
        if res.norm()<tolerance:
            E=float(e)+perm+.5*mu.flatten()@(H@mu.flatten())-(mu*field).sum()
            return dict(energy=float(E),dipoles=mu,residual=float(res.norm()),iterations=it)
        new=torch.linalg.solve(H,(field+ef).flatten()).reshape_as(mu)
        mu=damping*mu+(1-damping)*new
    raise RuntimeError("periodic polarization failed to converge")

def pyscf_periodic_qm_field(z,positions,sites,charges,cell,*,charge=0,spin=0,
                            basis="def2-svp",method="uhf",separation=.05,
                            field_step=1e-4,rcut_hcore=None,rcut_ewald=None):
    """Explicit mean-field periodic QM/point-dipole adapter.

    Approximate each induced dipole by six displaced charges. The QM field
    is a central derivative of fully converged embedded energies, so this
    is extremely expensive. MM internal interactions use the point-dipole
    Ewald kernel, not the auxiliary charge-pair self energy. Converge both
    separation and field_step; reject SCF failure/root changes externally.
    """
    import numpy as np
    from .metal_reference import reference_energy
    M=np.asarray(sites,dtype=float);q=np.asarray(charges,dtype=float)
    A=np.asarray(cell,dtype=float)
    if M.shape!=(len(q),3) or abs(q.sum()+charge)>1e-8 or min(separation,field_step)<=0:
        raise ValueError("neutral full cell and positive difference steps required")
    delta=.5*separation*np.eye(3)
    plus=(M[:,None,:]+delta[None,:,:]).reshape(-1,3)
    minus=(M[:,None,:]-delta[None,:,:]).reshape(-1,3)
    coords=np.concatenate((M,plus,minus))
    def energy(mu):
        v=np.asarray(mu,dtype=float).flatten()/separation
        return reference_energy(z,positions,charge=charge,spin=spin,basis=basis,
                    method=method,mm_positions=coords,mm_charges=np.concatenate((q,v,-v)),
                    cell=A,rcut_hcore=rcut_hcore,rcut_ewald=rcut_ewald,
                    tolerance=1e-11).energy
    def solve(mu):
        x=mu.detach().cpu().numpy();e=energy(x);field=np.zeros_like(x)
        for i,j in np.ndindex(x.shape):
            d=np.zeros_like(x);d[i,j]=field_step
            field[i,j]=-(energy(x+d)-energy(x-d))/(2*field_step)
        return e,torch.as_tensor(field,dtype=mu.dtype)
    return solve

def periodic_variational_forces(R,q,alpha,cell,qm_energy,*,mm_indices=None,
                                eta=.3,real_shell=3,reciprocal_shell=5,
                                tolerance=1e-8,max_iter=100,damping=.5):
    """Analytic envelope forces for differentiable QM energy at fixed dipoles.

    qm_energy(full_geometry,mu) includes embedded QM energy (not MM/MM).
    It must supply differentiable nuclear and dipole partial derivatives
    after electronic optimization. No numerical PySCF adapter fallback.
    """
    R=torch.as_tensor(R,dtype=torch.float64).detach()
    ids=list(range(len(R))) if mm_indices is None else list(mm_indices)
    if not ids or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=len(R):
        raise ValueError("invalid MM indices")
    q=torch.as_tensor(q,dtype=R.dtype);a=torch.as_tensor(alpha,dtype=R.dtype)
    kw=dict(eta=eta,real_shell=real_shell,reciprocal_shell=reciprocal_shell)
    def solve(mu):
        v=mu.detach().requires_grad_(True);e=qm_energy(R,v)
        f=torch.autograd.grad(e,v,allow_unused=True)[0] if e.requires_grad else None
        return e.detach(),-f.detach() if f is not None else torch.zeros_like(v)
    result=polarizable_periodic(R[ids],q,a,cell,solve,**kw,tolerance=tolerance,max_iter=max_iter,damping=damping)
    x=R.requires_grad_(True);mu=result["dipoles"].detach()
    D,T=periodic_dipole_kernel(x[ids],cell,**kw,create_graph=True)
    H=torch.diag(a.repeat_interleave(3).reciprocal())-T.permute(0,2,1,3).reshape(3*len(ids),3*len(ids))
    field=-torch.einsum("ija,j->ia",D,q)
    E=qm_energy(x,mu)+ewald_charge_energy(x[ids],q,cell,**kw)+.5*mu.flatten()@(H@mu.flatten())-(mu*field).sum()
    f=-torch.autograd.grad(E,x)[0]
    if not torch.isfinite(f).all():raise RuntimeError("nonfinite polarization force")
    result.update(energy=float(E.detach()),forces=f.detach())
    return result
