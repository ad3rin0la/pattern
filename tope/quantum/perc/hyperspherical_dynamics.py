"""Hybrid variational interfaces and matrix-free nuclear propagation.

Physical orbital/real-space cross matrix elements must be supplied in a
common antisymmetric Hilbert space. No fictitious molecular integrals.
Atomic units throughout. Fixed chart derivatives only.
"""
import math
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator,eigsh,gmres


def block_action(pp,qq,pq,qp,npdim,nqdim):
    """Hermitian P+Q block action without storing global matrices.
    pp/qq: self-adjoint actions; pq and qp must be adjoints.
    """
    def action(x):
        if x.shape!=(npdim+nqdim,):raise ValueError("block vector shape")
        a,b=x[:npdim],x[npdim:]
        return torch.cat((pp(a)+pq(b),qp(a)+qq(b)))
    return action


def lowest_states(action,dimension,nstates,*,tol=1e-9,maxiter=None,seed=4):
    """CPU real matrix-free eigensolver, with explicit residual and
    orthogonality audit. Solver does not differentiate through iterations.
    Uses O(dimension*ncv) memory, not O(dimension^2).
    """
    if not 0<nstates<dimension or tol<=0:raise ValueError("invalid Ritz controls")
    def mv(v):
        with torch.no_grad():
            x=action(torch.from_numpy(np.array(v,copy=True,dtype=np.float64)))
            if x.shape!=(dimension,) or x.dtype!=torch.double or x.device.type!="cpu" or not torch.isfinite(x).all():
                raise ValueError("finite real CPU FP64 action required")
            return x.numpy()
    rng=np.random.default_rng(seed)
    a,b=rng.normal(size=dimension),rng.normal(size=dimension)
    ab=np.dot(a,mv(b));ba=np.dot(b,mv(a))
    if abs(ab-ba)>tol*max(1,abs(ab),abs(ba)):raise ValueError("non-Hermitian action probe")
    op=LinearOperator((dimension,dimension),matvec=mv,dtype=np.float64)
    e,v=eigsh(op,k=nstates,which="SA",tol=tol*.05,maxiter=maxiter,v0=a)
    order=np.argsort(e);e=e[order];v=v[:,order]
    residual=np.array([np.linalg.norm(mv(v[:,i])-e[i]*v[:,i]) for i in range(nstates)])
    orth=np.linalg.norm(v.T@v-np.eye(nstates))
    if residual.max()>tol or orth>tol:raise RuntimeError("Ritz residual or orthogonality audit failed")
    return torch.from_numpy(e),torch.from_numpy(v),torch.from_numpy(residual)


def stationary_chart_energy(action,states,weights,*,residual_tol=1e-7,metric_action=None,
                            cross_gap=None,minimum_gap=1e-6):
    """Stationary Rayleigh-Ritz envelope for externally converged fixed
    coefficient states. Includes all differentiable H and S derivatives,
    including moving basis/Pulay terms when action builders supply them.
    Does not generate orbital derivatives or optimize rank-changing bases.
    Equal weight within a degenerate block is the smooth ensemble case.
    """
    V=states.detach()
    w=torch.as_tensor(weights).to(V.real)
    if V.ndim!=2 or w.shape!=(V.shape[1],) or (w<0).any() or not torch.allclose(w.sum(),w.new_ones(())):
        raise ValueError("normalized ensemble weights required")
    if cross_gap is not None and cross_gap<minimum_gap:raise RuntimeError("external state gap too small")
    HV=torch.stack([action(v) for v in V.mT],1)
    SV=V if metric_action is None else torch.stack([metric_action(v) for v in V.mT],1)
    I=torch.eye(V.shape[1],dtype=V.dtype,device=V.device)
    if not torch.allclose(V.mH@SV,I,atol=residual_tol,rtol=0):raise ValueError("metric orthogonality failed")
    e=(V.conj()*HV).sum(0).real
    residual=(HV-SV*e).norm(dim=0)
    if residual.max().detach()>residual_tol:raise RuntimeError("nonstationary electronic state")
    if len(e)>1:
        gap=(e[:,None]-e[None,:]).abs()
        if ((gap.detach()<minimum_gap)&((w[:,None]-w[None,:]).abs()>1e-10)).any():
            raise RuntimeError("unequal weights in near-degenerate block")
    # Attach metric response while preserving numerical stationary energy.
    norm=(V.conj()*SV).sum(0).real
    return ((e-e.detach()*(norm-norm.detach()))*w).sum()


def cusp_weak_form(base,gradient,log_jastrow,gradient_jastrow,potential,weights):
    """Galerkin weak form for Psi=e^J phi in physical Cartesian quadrature.
    base[q,a] and gradient[q,a,...] are already antisymmetric amplitudes
    and gradients in electron coordinates, from a common orbital/HS chart.
    Returns H,S; includes both Jastrow gradient and potential, no
    non-Hermitian transcorrelated approximation. Caller converges quadrature
    and avoids exact singular points. Electron masses=1 in atomic units.
    """
    if base.ndim!=2 or gradient.shape[:2]!=base.shape or log_jastrow.shape!=(len(base),) or gradient_jastrow.shape!=(len(base),*gradient.shape[2:]) or potential.shape!=(len(base),) or weights.shape!=(len(base),):
        raise ValueError("cusp quadrature shape mismatch")
    if (weights<0).any() or not torch.isfinite(log_jastrow).all() or not torch.isfinite(potential).all():
        raise ValueError("finite nonsingular quadrature required")
    a=base.shape[1];g=gradient.reshape(len(base),a,-1)
    j=gradient_jastrow.reshape(len(base),-1)
    scale=weights*torch.exp(2*log_jastrow)
    D=g+base[:,:,None]*j[:,None,:]
    S=base.mH@(scale[:,None]*base)
    H=.5*torch.einsum("qai,q,qbi->ab",D.conj(),scale,D)+base.mH@((scale*potential)[:,None]*base)
    return H,S


def project_complement(overlap,orbital_dim,*,floor=1e-10):
    """Orthogonalize raw Q against P in common positive overlap metric.
    Return fixed-rank coefficient transform B with B^H S B=I.
    Reject dependent basis; discrete rank selection is chart planning.
    """
    n=len(overlap)
    if overlap.shape!=(n,n) or not 0<orbital_dim<n or not torch.allclose(overlap,overlap.mH):
        raise ValueError("common metric and nonempty P,Q required")
    S=overlap; p=orbital_dim
    L,info=torch.linalg.cholesky_ex(S[:p,:p])
    if int(info):raise RuntimeError("singular orbital metric")
    I=torch.eye(n,dtype=S.dtype,device=S.device)
    P=I[:,:p]@torch.linalg.solve_triangular(L.mH,I[:p,:p],upper=True)
    Q=I[:,p:]-P@(P.mH@S@I[:,p:])
    T=Q.mH@S@Q; e,U=torch.linalg.eigh((T+T.mH)/2)
    keep=e.detach()>floor
    if not keep.any():raise RuntimeError("no independent complementary space")
    B=torch.cat((P,Q@(U[:,keep]/e[keep].sqrt())),1)
    if not torch.allclose(B.mH@S@B,torch.eye(B.shape[1],dtype=B.dtype,device=B.device),atol=1e-7,rtol=0):
        raise RuntimeError("common metric audit failed")
    return B


class CovariantRadial:
    """Uniform radial grid, finite-difference Galerkin kinetic term.
    links[i]=<Phi_i|Phi_{i+1}> (raw overlap, not polar replacement).
    Raw overlaps preserve the projected kinetic geometric correction.
    Dirichlet ghosts; local channel actions may be matrix-free.
    """
    def __init__(self,grid,channels,local_action,*,mass=1.,links=None):
        if grid.ndim!=1 or len(grid)<2 or channels<1 or mass<=0 or (grid<=0).any():
            raise ValueError("invalid radial grid")
        h=grid[1]-grid[0]
        if h<=0 or not torch.allclose(grid.diff(),h.expand(len(grid)-1)):
            raise ValueError("uniform increasing radial grid required")
        if links is not None:
            if links.shape!=(len(grid)-1,channels,channels) or not torch.isfinite(links).all() or torch.linalg.svdvals(links).max()>1+1e-7:
                raise ValueError("invalid frame overlaps")
        self.grid=grid;self.channels=channels;self.local_action=local_action
        self.links=links;self.scale=1/(2*mass*h*h)

    def action(self,x):
        if x.shape!=(len(self.grid),self.channels):raise ValueError("radial amplitude shape")
        forward=x[1:];back=x[:-1]
        if self.links is not None:
            U=self.links.to(x)
            forward=torch.einsum("rij,rj->ri",U,forward)
            back=torch.einsum("rji,rj->ri",U.conj(),back)
        zero=torch.zeros_like(x[:1])
        T=self.scale*(2*x-torch.cat((forward,zero))-torch.cat((zero,back)))
        V=self.local_action(x)
        if V.shape!=x.shape:raise ValueError("local channel action mismatch")
        return T+V

    def step(self,state,dt,*,tol=1e-10,maxiter=200):
        """Matrix-free Crank-Nicolson real-time step; audit residual and norm.
        CPU complex128; time-independent Hermitian H for the step.
        Does not differentiate through GMRES or update nuclear geometries.
        """
        if dt<=0 or tol<=0 or state.device.type!="cpu":raise ValueError("positive step and CPU state required")
        x=state.detach().to(torch.complex128)
        shape=x.shape;n=x.numel()
        def H(v):
            return self.action(torch.from_numpy(np.array(v,copy=True)).reshape(shape)).reshape(-1).detach().numpy()
        v=x.reshape(-1).numpy()
        rhs=v-.5j*dt*H(v)
        def mv(y):return y+.5j*dt*H(y)
        A=LinearOperator((n,n),matvec=mv,dtype=np.complex128)
        y,info=gmres(A,rhs,rtol=tol*.1,atol=0,maxiter=maxiter)
        err=np.linalg.norm(mv(y)-rhs)/max(np.linalg.norm(rhs),1e-30)
        normerr=abs(np.linalg.norm(y)-np.linalg.norm(v))/max(np.linalg.norm(v),1e-30)
        if info or max(err,normerr)>tol:raise RuntimeError("radial propagation audit failed")
        return torch.from_numpy(y.reshape(shape)),dict(residual=float(err),norm_error=float(normerr))


def hybrid_quadrature_ritz(orbital_values,orbital_gradients,angular_values,angular_gradients,
                           log_jastrow,gradient_jastrow,potential,weights,*,nstates=1,
                           state_weights=None,metric_floor=1e-10,residual_tol=1e-7,
                           gap_tol=1e-6):
    """Physical common-space orbital/HS Rayleigh-Ritz coupling.
    Input columns are already antisymmetric many-electron trial states
    (e.g. evaluations of native orbital tensor states and HS complements)
    on the SAME physical quadrature. All columns share one Jastrow.
    The only dense matrices are the selected trial-span Gram/Hamiltonian.
    No orbital-state amplitude evaluator or physical quadrature is supplied.
    The force graph differentiates H and S at fixed stationary coefficients,
    including live basis/integral/Jastrow derivatives from caller.
    """
    if orbital_values.ndim!=2 or angular_values.ndim!=2 or orbital_values.shape[0]!=angular_values.shape[0]:
        raise ValueError("common quadrature required")
    p=orbital_values.shape[1];q=angular_values.shape[1]
    if min(p,q,nstates)<1 or nstates>p+q:raise ValueError("invalid trial dimensions")
    base=torch.cat((orbital_values,angular_values),1)
    grad=torch.cat((orbital_gradients,angular_gradients),1)
    H,S=cusp_weak_form(base,grad,log_jastrow,gradient_jastrow,potential,weights)
    # Freeze eigensolver coordinates; use full metric response below.
    with torch.no_grad():
        B=project_complement(S.detach(),p,floor=metric_floor)
        if B.shape[1]!=p+q:raise RuntimeError("dependent moving chart; replan outside force evaluation")
        A=B.mH@H.detach()@B
        e,U=torch.linalg.eigh((A+A.mH)/2)
        V=B@U[:,:nstates]
        gap=float(e[nstates]-e[nstates-1]) if nstates<len(e) else None
    w=H.real.new_full((nstates,),1/nstates) if state_weights is None else torch.as_tensor(state_weights).to(H.real)
    E=stationary_chart_energy(lambda x:H@x,V,w,metric_action=lambda x:S@x,
        residual_tol=residual_tol,cross_gap=gap,minimum_gap=gap_tol)
    return dict(energy=E,eigenvalues=e[:nstates],coefficients=V,
                overlap=S,hamiltonian=H,external_gap=gap,
                residuals=(H@V-S@V*e[:nstates]).norm(dim=0).detach())
