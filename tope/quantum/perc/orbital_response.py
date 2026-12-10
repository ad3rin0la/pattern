"""Dense orbital rotations, local UHF stability and implicit response (atomic units).

Reference algorithms: real float64, explicit Hessians, small orbital spaces.
No claim of global SCF stability or complex/spin-flip stability.
"""
import torch
from .compression.cholesky import coulomb_exchange

def rotation(n,pairs,k):
    a=k.new_zeros(n,n)
    if pairs:
        i,j=zip(*pairs);a[list(i),list(j)]=k;a[list(j),list(i)]=-k
    return torch.matrix_exp(a)

def uhf_orbital_model(h,eri,C,occupations):
    n=h.shape[0]
    if C.shape!=(2,n,n) or len(occupations)!=2:raise ValueError("invalid orbitals")
    pairs=[[(i,j) for i in range(k) for j in range(k,n)] for k in occupations]
    sizes=[len(p) for p in pairs]
    def orbitals(x):
        return torch.stack([C[i]@rotation(n,pairs[i],v) for i,v in enumerate(x.split(sizes))])
    def energy(x):
        c=orbitals(x)
        p=[c[i,:,:k]@c[i,:,:k].T for i,k in enumerate(occupations)]
        ja,ka=coulomb_exchange(eri,p[0]);jb,kb=coulomb_exchange(eri,p[1])
        return sum((p[i]*h).sum() for i in range(2))+.5*((p[0]+p[1])*(ja+jb)).sum()-.5*((p[0]*ka).sum()+(p[1]*kb).sum())
    return orbitals,energy,h.new_zeros(sum(sizes))

def orbital_stability(h,eri,result,*,max_variables=256,tolerance=1e-7):
    """Real, fixed Nalpha/Nbeta occupied-virtual UHF Hessian."""
    _,energy,x=uhf_orbital_model(h,eri,result.orbitals.detach(),result.occupations)
    if len(x)>max_variables:raise ValueError("orbital Hessian cap exceeded")
    if not len(x):return dict(eigenvalues=x,gradient=x,stable=True)
    g=torch.autograd.functional.jacobian(energy,x)
    H=torch.autograd.functional.hessian(energy,x)
    eig,v=torch.linalg.eigh((H+H.T)/2)
    return dict(eigenvalues=eig,modes=v,gradient=g,stable=bool(g.norm()<=tolerance and eig.min()>=-tolerance))

def optimize_orbitals(energy,x,*,max_iter=100,tolerance=1e-8,trust=.25,mode="minimum"):
    """Trust-limited dense Newton with line search on energy or gradient norm.

    Stationary mode preserves no specific root by itself; start near target
    and externally audit overlap. Returns final Hessian spectrum.
    """
    if mode not in ("minimum","stationary") or trust<=0:raise ValueError("invalid optimizer controls")
    x=x.detach().clone()
    if not len(x):return x,energy(x).detach(),x
    for _ in range(max_iter):
        g=torch.autograd.functional.jacobian(energy,x)
        H=torch.autograd.functional.hessian(energy,x);H=(H+H.T)/2
        e,v=torch.linalg.eigh(H)
        if g.norm()<tolerance and (mode=="stationary" or e.min()>=-tolerance):
            return x,energy(x).detach(),e
        if mode=="minimum":
            step=-(v@((v.T@g)/e.abs().clamp_min(1e-5)))
            if g.norm()<tolerance:step=trust*v[:,0]
        else:
            d=torch.where(e<0,-e.abs().clamp_min(1e-5),e.abs().clamp_min(1e-5))
            step=-(v@((v.T@g)/d))
        step=step*min(1.,trust/max(float(step.norm()),1e-30))
        old=energy(x) if mode=="minimum" else g.norm()
        for j in range(18):
            trial=x+step*(.5**j)
            value=energy(trial) if mode=="minimum" else torch.autograd.functional.jacobian(energy,trial).norm()
            if value<old:
                x=trial.detach();break
        else:raise RuntimeError("orbital optimizer line search failed")
    raise RuntimeError("orbital optimizer did not converge")

def response_gradient(energy,residual,x,R,*,singular_tol=1e-9):
    """Implicit derivative for r(x,R)=0: dE/dR=E_R-z^T r_R.

    Solve r_x^T z=E_x. All constraints/gauge freedoms must be removed from
    x; refuse singular response instead of silently pseudoinverting it.
    Works for differentiable residual callbacks, not arbitrary black boxes.
    """
    x=x.detach().requires_grad_(True);R=R.detach().requires_grad_(True)
    r=residual(x,R)
    if r.shape!=x.shape or r.norm()>1e-7:raise ValueError("stationary square residual required")
    A=torch.autograd.functional.jacobian(lambda t:residual(t,R),x).reshape(x.numel(),x.numel())
    b=torch.autograd.grad(energy(x,R),x,allow_unused=True)[0]
    if b is None:b=torch.zeros_like(x)
    if torch.linalg.svdvals(A).min()<singular_tol:raise ValueError("singular response Jacobian")
    z=torch.linalg.solve(A.T,b.flatten()).reshape_as(x)
    L=energy(x,R)-(z.detach()*residual(x,R)).sum()
    return torch.autograd.grad(L,R)[0],z

def state_specific_uhf(h,eri,S,C,occupations,*,constant=0.,mode="stationary",
                       tolerance=1e-8,max_iter=100,max_variables=256,min_overlap=.5):
    """Direct orbital optimization from a supplied spin-specific determinant.

    Returns canonical occupied/virtual blocks and root overlap. For a
    stationary excited determinant, retain the occupied subspace rather
    than imposing Aufbau. Dense real fixed-spin reference method.
    """
    from .open_shell import UHFResult
    if C.shape!=(2,len(h),len(h)) or not torch.allclose(C.mT@S@C,torch.eye(len(h),dtype=h.dtype,device=h.device),atol=1e-7):
        raise ValueError("S-orthonormal spin orbitals required")
    orbital,energy,x=uhf_orbital_model(h,eri,C,occupations)
    if len(x)>max_variables:raise ValueError("orbital optimization cap exceeded")
    y,e,spectrum=optimize_orbitals(energy,x,max_iter=max_iter,tolerance=tolerance,mode=mode)
    c=orbital(y).detach();p=torch.stack([c[i,:,:k]@c[i,:,:k].T for i,k in enumerate(occupations)])
    overlaps=[float(torch.linalg.svdvals(C[i,:,:k].T@S@c[i,:,:k]).min()) if k else 1. for i,k in enumerate(occupations)]
    if min(overlaps)<min_overlap:raise RuntimeError("target occupied subspace lost")
    ja,ka=coulomb_exchange(eri,p[0]);jb,kb=coulomb_exchange(eri,p[1])
    f=[h+ja+jb-ka,h+ja+jb-kb]
    eps=[]
    for i,k in enumerate(occupations):
        blocks=[];values=[]
        for lo,hi in ((0,k),(k,len(h))):
            v=c[i,:,lo:hi];a,b=torch.linalg.eigh(v.T@f[i]@v)
            blocks.append(v@b);values.append(a)
        c[i]=torch.cat(blocks,dim=1);eps.append(torch.cat(values))
    ms=(occupations[0]-occupations[1])/2
    ss=ms*ms+sum(occupations)/2-(c[0,:,:occupations[0]].T@S@c[1,:,:occupations[1]]).square().sum()
    residual=torch.linalg.norm(torch.stack([f[i]@p[i]@S-S@p[i]@f[i] for i in range(2)]))
    result=UHFResult(e+constant,p,c,torch.stack(eps),residual,0,ss,tuple(occupations))
    return result,dict(root_overlap=overlaps,hessian_eigenvalues=spectrum)
