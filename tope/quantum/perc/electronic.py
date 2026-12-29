"""Native integral-driven closed-shell SCF, no external quantum solver.

All inputs in atomic units; ERIs in spatial chemists' notation (pq|rs).
Native molecular integral generation is available in .integrals. Analytic
nuclear derivatives, open-shell methods and periodic embedding are separate work. This is a molecular RHF reference path.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .compression.cholesky import coulomb_exchange


@dataclass(frozen=True)
class SCFResult:
    energy: Tensor
    density: Tensor
    orbitals: Tensor
    orbital_energies: Tensor
    residual: Tensor
    iterations: int


def rhf(h: Tensor, eri: Tensor, overlap: Tensor, electrons: int, *,
        constant=0., initial_density=None, max_iter=200, tolerance=1e-9,
        damping=0.5, core_correction=None, execution=None):
    """Solve RHF with symmetric orthogonalization and damped density iteration.

    core_correction is a real symmetric one-electron operator; it must not
    double count the baseline. No analytic nuclear forces are implied.
    """
    n = h.shape[0]
    if (h.shape != (n,n) or overlap.shape != (n,n) or
            eri.shape != (n,n,n,n) or not 0 < electrons <= 2*n or electrons % 2):
        raise ValueError("invalid integrals or closed-shell electron count")
    if not 0 <= damping < 1 or max_iter < 1 or tolerance <= 0:
        raise ValueError("invalid SCF controls")
    if any(x.is_complex() for x in (h, eri, overlap)):
        raise ValueError("this reference solver supports real integrals only")
    if core_correction is not None:
        if core_correction.shape != h.shape:
            raise ValueError("invalid core correction")
        h = h + core_correction
    if not torch.allclose(h,h.T) or not torch.allclose(overlap,overlap.T):
        raise ValueError("expected symmetric core and overlap")
    eigh = torch.linalg.eigh if execution is None else execution.eigh
    s,u = eigh(overlap)
    if torch.any(s <= 1e-10):
        raise ValueError("overlap must be positive definite")
    x = (u * s.rsqrt()) @ u.T
    def diagonalize(f):
        eps,c = eigh(x.T @ f @ x)
        c = x @ c
        occ = c[:, :electrons//2]
        return eps,c,2*occ@occ.T
    def fock(p):
        j,k=coulomb_exchange(eri,p)
        return h+j-.5*k
    p = diagonalize(h)[2] if initial_density is None else initial_density
    for step in range(1,max_iter+1):
        f = fock(p)
        eps,c,new = diagonalize(f)
        residual = torch.linalg.norm(x.T @ (f@p@overlap-overlap@p@f) @ x)
        if torch.linalg.norm(new-p) <= tolerance and residual <= tolerance:
            energy = torch.as_tensor(constant, dtype=h.dtype, device=h.device) + .5*(new*(h+fock(new))).sum()
            return SCFResult(energy,new,c,eps,residual,step)
        p = damping*p + (1-damping)*new
    raise RuntimeError("native RHF failed to converge")


def point_charge_nuclear_energy(positions, nuclear_charges, mm_positions, mm_charges):
    """QM-nuclear/MM-charge energy only, not electronic embedding integrals."""
    r = torch.cdist(positions,mm_positions)
    if torch.any(r == 0):
        raise ValueError("coincident point charges")
    return (nuclear_charges[:,None]*mm_charges[None,:]/r).sum()


@dataclass(frozen=True)
class ElectronicSheafResult:
    """Stationary fixed-chart state; energy components in Hartree."""
    energy: float
    electronic_energy: float
    sheaf_energy: float
    coupling_energy: float
    wavefunction: Tensor
    stalks: dict
    electronic_residual: float
    stalk_residual: float
    converged: bool
    history: tuple
    reason: str
    stability_minimum: float | None
    backend: str
    model: object = None

def coupled_active_space(source,representation,couplings,sources,*,target,backend="fci",native_kernel=None,
                         initial_stalks=None,max_iterations=100,electronic_tol=1e-8,stalk_tol=1e-9,
                         energy_tol=1e-10,state_tol=1e-8,sweeps=8,seed=0,max_nnz=1000000,
                         max_operator_elements=12000000,stability=True,dmrg_options=None):
    """Reciprocal spin-free electronic/sheaf block minimization.

    E = <psi|H0|psi> + 1/2 x^T K x - b^T x + sum_a x_a <psi|W_a|psi>.
    All energy quantities, including K,b,W, are in Hartree (stalk units
    caller-declared). Source is real orthonormal spatial IntegralColumns.
    coupling[cell] has shape (stalk_dim,norb,norb), real symmetric; absent
    entries mean explicit zero. Only active cells may couple directly.
    K,T,G and support are frozen during a stationary solve.

    fci uses an independent spin-sector determinant diagonalization;
    su2 uses the reduced native tree sweep; weighted uses native
    complementary operators. All three are audited against the original
    determinant Hamiltonian in <=6 spatial orbitals (bounded reference).
    DMRG rank is representation.resolution.rank. No global-minimum claim.
    """
    from .spinor import integral_source
    source = integral_source(source)
    import math
    import numpy as np
    from scipy.sparse.linalg import cg
    from scipy.linalg import eigh,null_space
    from itertools import product
    from .topology_refinement import EnergeticSheafRepresentation
    from .compression.direct_integrals import IntegralColumns
    from .compression.benchmark_carbonic_anhydrase import fci_row
    from .compression.metal_benchmark import reference,matrix
    from .compression.spin_tree import orbital_site,balanced
    from .compression.state_transport import dense_tree_state
    from .compression.su2_dmrg import SU2TreeDMRG
    if not isinstance(source,IntegralColumns) or not isinstance(representation,EnergeticSheafRepresentation):raise TypeError("integral source and frozen energetic sheaf required")
    if backend not in ("fci","su2","weighted") or backend=="weighted" and native_kernel is None:raise ValueError("invalid electronic backend")
    if not 2<=source.n<=6 or max_iterations<1 or sweeps<1 or max_operator_elements<1 or not all(math.isfinite(v) and v>0 for v in (electronic_tol,stalk_tol,energy_tol,state_tol)):raise ValueError("invalid coupled solve controls or active-space size")
    if representation.resolution.precision!="float64":raise ValueError("audited coupled active space uses float64")
    if len(target)!=3 or any(not isinstance(v,int) for v in target):raise ValueError("integer target (N,2S,2M) required")
    N,S,M=target;n=source.n
    if not 0<N<=2*n or S<abs(M) or S>min(N,2*n-N) or (S-M)%2 or (N-S)%2:raise ValueError("invalid spin/particle target")
    h=source.h.detach().cpu().double()
    if h.shape!=(n,n) or source.h.is_complex() or not torch.isfinite(h).all() or not torch.allclose(h,h.T,rtol=0,atol=1e-12) or not math.isfinite(source.constant):raise ValueError("invalid one-electron integrals")
    K,off=representation.stiffness(max_nnz=max_nnz)
    if set(sources)!=set(off) or set(couplings)-representation.complex.active:raise ValueError("sources must cover stalks; coupling requires active cells")
    b=np.zeros(K.shape[0]);V={};x0=np.zeros_like(b)
    if initial_stalks is not None and set(initial_stalks)!=set(off):raise ValueError("initial stalk chart mismatch")
    for c,s in off.items():
        q=np.asarray(sources[c])
        if np.iscomplexobj(q) or q.shape!=(s.stop-s.start,) or not np.isfinite(q).all() or (c not in representation.complex.active and np.any(q)):raise ValueError("invalid stalk source")
        b[s]=q
        if initial_stalks is not None:
            v=np.asarray(initial_stalks[c])
            if np.iscomplexobj(v) or v.shape!=q.shape or not np.isfinite(v).all():raise ValueError("invalid initial stalk")
            x0[s]=v
        if c in couplings:
            W=np.asarray(couplings[c])
            if np.iscomplexobj(W) or W.shape!=(len(q),n,n) or not np.isfinite(W).all() or not np.allclose(W,W.transpose(0,2,1),rtol=0,atol=1e-12):raise ValueError("real symmetric spin-free coupling matrices required")
            for j,w in enumerate(W):
                if np.any(w):V[s.start+j]=np.array(w,dtype=float,copy=True)
    expected_dim=math.comb(n,(N+M)//2)*math.comb(n,(N-M)//2)
    if (len(V)+4)*expected_dim*expected_dim>max_operator_elements:raise ValueError("determinant audit workspace cap exceeded")
    row=fci_row(source,target)
    if not np.isfinite(row["g"]).all():raise ValueError("nonfinite two-electron integrals")
    _,ops,_,dim,_=reference(row)
    ids=ops["energy"].indices
    H0=ops["energy"].matrix.numpy()+float(source.constant)*np.eye(dim)
    spin2=ops["spin_residual"].matrix.numpy()
    ev,U=eigh(spin2);B=U[:,np.abs(ev)<1e-8]
    if not B.shape[1]:raise ValueError("target spin sector absent")
    if (len(V)+4)*dim*dim>max_operator_elements:raise ValueError("determinant audit workspace cap exceeded")
    W={j:matrix(ids,n,[(w[p,q],[(2*p+s,1),(2*q+s,0)]) for p,q,s in product(range(n),range(n),range(2))]).numpy() for j,w in V.items()}
    projected=B.T@H0@B;projected_W={j:B.T@w@B for j,w in W.items()}
    def linear(rhs):
        if not np.any(rhs):return np.zeros_like(rhs)
        y,info=cg(K,rhs,rtol=min(stalk_tol*.01,1e-12),atol=0.,maxiter=3000)
        if info or np.linalg.norm(K@y-rhs)>stalk_tol*max(1.,np.linalg.norm(rhs)):raise RuntimeError("coupled stalk linear solve failed")
        return y
    def heff(x):
        return H0+sum((x[j]*w for j,w in W.items()),np.zeros_like(H0))
    def moments(v):
        g=np.zeros_like(b)
        for j,w in W.items():g[j]=v@(w@v)
        return g
    model=None;tree=representation.resolution.tree
    if backend!="fci":
        tree=balanced(range(n)) if tree is None else tree
        kw=dict(dmrg_options or {})
        if set(kw)&{"cap","seed","native_kernel"}:raise ValueError("representation owns rank and backend")
        kw.setdefault("local_limit",512)
        if backend=="weighted":
            from .compression.weighted_complementary import WeightedSU2
            model=WeightedSU2([orbital_site()]*n,tree,target,representation.resolution.rank,seed=seed,native_kernel=native_kernel,**kw)
        else:model=SU2TreeDMRG([orbital_site()]*n,tree,target,representation.resolution.rank,seed=seed,**kw)
    def electronic(x):
        if backend=="fci":
            A=projected+sum((x[j]*w for j,w in projected_W.items()),np.zeros_like(projected))
            _,u=eigh(A,subset_by_index=(0,0))
            return B@u[:,0]
        shift=sum((x[j]*w for j,w in V.items()),np.zeros((n,n)))
        eff=IntegralColumns(h+torch.as_tensor(shift,dtype=h.dtype),source.diagonal,source.column,source.constant)
        model.history=[]
        if backend=="weighted":model.sweep(eff,sweeps=sweeps,tolerance=electronic_tol*.01)
        else:
            from .compression.benchmark_su2_dmrg import molecular
            terms,_=molecular(fci_row(eff,target))
            model.sweep(terms,sweeps=sweeps,tolerance=electronic_tol*.01)
        full=dense_tree_state(model,max_dim=4096)
        v=full[ids].detach().cpu().numpy()
        norm=np.linalg.norm(v)
        if abs(norm-1)>1e-8 or float(v@spin2@v)>1e-8:raise RuntimeError("electronic state left audited particle/spin sector")
        return v/norm
    x=linear(b) if initial_stalks is None else x0
    hist=[];old_energy=None;converged=False;reason="iteration limit"
    for it in range(max_iterations):
        v=electronic(x);g=moments(v)
        nxt=linear(b-g)
        ee=float(v@H0@v);es=float(.5*nxt@(K@nxt)-b@nxt);ec=float(nxt@g);total=ee+es+ec
        A=heff(nxt);lam=float(v@A@v)
        re=float(np.linalg.norm(A@v-lam*v));rx=float(np.linalg.norm(K@nxt-b+g))
        dx=float(np.linalg.norm(nxt-x));de=math.inf if old_energy is None else abs(total-old_energy)
        if not all(math.isfinite(t) for t in (ee,es,ec,total,re,rx,dx)):raise RuntimeError("nonfinite joint energy")
        hist.append(dict(iteration=it,electronic_energy=ee,sheaf_energy=es,coupling_energy=ec,energy=total,electronic_residual=re,stalk_residual=rx,stalk_change=dx,energy_change=None if old_energy is None else de))
        if old_energy is not None and total>old_energy+max(energy_tol*10,1e-12):
            reason="variational descent audit failed";x=nxt;break
        x=nxt
        if re<=electronic_tol and rx<=stalk_tol and dx<=state_tol and de<=energy_tol:
            converged=True;reason="audited reciprocal stationarity";break
        old_energy=total
    # Optional relaxed electronic Hessian on the tangent of the real unit
    # sphere after eliminating x. Negative curvature identifies a saddle,
    # but a nonnegative local Hessian does not certify the global minimum.
    minimum=None
    if stability and converged:
        u=B.T@v;Q=null_space(u[None,:])
        if Q.shape[1]:
            Y=B@Q;D=2*(Y.T@A@Y-lam*np.eye(Q.shape[1]))
            if W:
                J=np.zeros((len(b),Q.shape[1]))
                for j,w in W.items():J[j]=2*(v@w@Y)
                inv=np.column_stack([linear(j) for j in J.T])
                D-=J.T@inv
            minimum=float(eigh((D+D.T)*.5,subset_by_index=(0,0),eigvals_only=True)[0])
    psi=torch.zeros(4**n,dtype=torch.float64);psi[ids]=torch.as_tensor(v.copy())
    return ElectronicSheafResult(total,ee,es,ec,psi,{c:x[s].copy() for c,s in off.items()},re,rx,converged,tuple(hist),reason,minimum,backend,model)


class SpinSectorEmbedding:
    """Bounded differentiable one-body projection into a fixed real spin sector.

    IntegralColumns provides the frozen baseline (including its constant).
    Differentiable changes of one-electron integrals use project_one_body;
    arbitrary differentiable projected H0 is accepted by nonlinear_embedding.
    No differentiation through orbital selection or the determinant spin basis.
    """
    def __init__(self,source,target,*,max_elements=12000000):
        from .spinor import integral_source
        source = integral_source(source)
        import math
        from itertools import product
        from .compression.benchmark_carbonic_anhydrase import fci_row
        from .compression.metal_benchmark import reference,matrix
        n=source.n
        if not 2<=n<=6 or len(target)!=3 or any(not isinstance(v,int) for v in target):raise ValueError("bounded real active space required")
        N,S,M=target
        if not 0<N<=2*n or S<abs(M) or S>min(N,2*n-N) or (S-M)%2 or (N-S)%2:raise ValueError("invalid spin target")
        dim=math.comb(n,(N+M)//2)*math.comb(n,(N-M)//2)
        pairs=tuple((i,j) for i in range(n) for j in range(i+1))
        if (len(pairs)+n*n+8)*dim*dim>max_elements:raise ValueError("spin-sector projection budget exceeded")
        row=fci_row(source,target)
        if not all(math.isfinite(float(t)) for k in ("h","g") for t in row[k]) or not math.isfinite(row["ec"]):raise ValueError("nonfinite integrals")
        if source.h.is_complex() or not torch.allclose(source.h,source.h.T,atol=1e-12,rtol=0):raise ValueError("real symmetric integrals required")
        _,ops,_,_,_=reference(row);self.ids=ops["energy"].indices
        ev,U=torch.linalg.eigh(ops["spin_residual"].matrix)
        self.B=U[:,ev.abs()<1e-8]
        if not self.B.shape[1]:raise ValueError("empty target spin sector")
        self.H0=self.B.T@ops["energy"].matrix@self.B+float(source.constant)*torch.eye(self.B.shape[1],dtype=torch.double)
        channels=[]
        for p,q in pairs:
            terms=[(1.,[(2*p+s,1),(2*q+s,0)]) for s in range(2)]
            if p!=q:terms.extend([(1.,[(2*q+s,1),(2*p+s,0)]) for s in range(2)])
            channels.append(self.B.T@matrix(self.ids,n,terms)@self.B)
        self.channels=torch.stack(channels);self.pairs=pairs;self.n=n;self.target=target
    def project_one_body(self,W):
        if not isinstance(W,Tensor):W=torch.as_tensor(W,dtype=torch.double)
        if W.dtype!=torch.float64 or W.is_complex() or W.shape[-2:]!=(self.n,self.n) or not torch.isfinite(W).all() or not torch.allclose(W,W.mT,rtol=0,atol=1e-12):raise ValueError("real symmetric double spatial operators required")
        return torch.einsum("...a,aij->...ij",torch.stack([W[...,p,q] for p,q in self.pairs],dim=-1),self.channels.to(W))
    def wavefunction(self,v):
        full=v.new_zeros(4**self.n)
        return full.index_copy(0,torch.as_tensor(self.ids,device=v.device,dtype=torch.long),self.B.to(v)@v)

@dataclass(frozen=True)
class NonlinearEmbeddingResult:
    energy: Tensor
    electronic_energy: Tensor
    sheaf_energy: Tensor
    coupling_energy: Tensor
    electronic_state: Tensor
    stalk_state: Tensor
    electronic_residual: float
    stalk_residual: float
    stability_minimum: float
    gap: float
    iterations: int
    differentiable: bool

def nonlinear_embedding(H,K,b,W,quartic,beta,*,initial=None,starts=(),tol=1e-8,max_iterations=300,stability_tol=1e-7,differentiate=True,max_dofs=512):
    """Nonlinear real spin-sector variational energy with implicit derivatives.

    E(v,x)=v^T H v + x^T K x/2 - b^T x + sum q_a x_a^4/4
           + sum (x_a+beta_a x_a^2/2) v^T W_a v.
    K SPD; q strictly positive makes the classical energy coercive. All
    quantities in Hartree and a declared physical stalk coordinate basis.
    Numerical stationary search uses the exact lowest electronic root
    and analytic reduced gradient. Reject degenerate or unstable branches.
    First-order implicit state derivatives use the normalized KKT system;
    higher-order arbitrary state derivatives are not supported. No
    differentiation through chart changes, root switches or solver steps.
    """
    import math
    import numpy as np
    from scipy.optimize import minimize,root
    from scipy.linalg import null_space
    tensors=(H,K,b,W,quartic,beta)
    if any(not isinstance(t,Tensor) or t.dtype!=torch.float64 or t.is_complex() or t.device!=H.device or not torch.isfinite(t).all() for t in tensors):raise ValueError("finite real float64 tensors on a common device required")
    d=H.shape[0];n=b.numel()
    if H.shape!=(d,d) or b.shape!=(n,) or K.shape!=(n,n) or W.shape!=(n,d,d) or quartic.shape!=(n,) or beta.shape!=(n,) or min(d,n)<1 or d+n+1>max_dofs:raise ValueError("embedding shapes or workspace cap")
    if not all(math.isfinite(t) and t>0 for t in (tol,stability_tol)) or max_iterations<1:raise ValueError("invalid solver controls")
    if any(not torch.allclose(t,t.mT,atol=1e-12,rtol=0) for t in (H,K,W)) or (quartic<=0).any():raise ValueError("symmetric operators and strictly positive quartic required")
    _,info=torch.linalg.cholesky_ex(K.detach())
    if int(info):raise ValueError("SPD stalk stiffness required")
    h,k,load,w,q,be=(t.detach().cpu().numpy() for t in tensors)
    def reduced(x):
        a=x+.5*be*x*x
        e,U=np.linalg.eigh(h+np.einsum("a,aij->ij",a,w));v=U[:,0]
        g=np.einsum("i,aij,j->a",v,w,v)
        f=float(e[0]+.5*x@k@x-load@x+.25*np.dot(q,x**4))
        grad=k@x-load+q*x**3+(1+be*x)*g
        return f,grad,e,v
    guesses=(np.linalg.solve(k,load) if initial is None else initial,*starts);accepted=[]
    for guess in guesses:
        x0=np.asarray(guess,dtype=float)
        if x0.shape!=(n,) or not np.isfinite(x0).all():raise ValueError("invalid initial stalks")
        out=minimize(lambda x:reduced(x)[:2],x0,jac=True,method="BFGS",options={"gtol":tol*.05,"maxiter":max_iterations})
        x=out.x;f,grad,e,v=reduced(x)
        if np.isfinite(f) and np.linalg.norm(grad)>tol and np.linalg.norm(grad)<1e-4:
            polished=root(lambda y:reduced(y)[1],x,tol=tol*.05)
            if np.linalg.norm(reduced(polished.x)[1])<np.linalg.norm(grad):
                x=polished.x;f,grad,e,v=reduced(x)
        if not np.isfinite(f) or np.linalg.norm(grad)>tol:continue
        gap=float(e[1]-e[0]) if d>1 else math.inf
        if gap<=stability_tol:continue
        # Full real constrained tangent Hessian, including mixed response.
        Q=null_space(v[None,:])
        Hx=h+np.einsum("a,aij->ij",x+.5*be*x*x,w)
        g=np.einsum("i,aij,j->a",v,w,v)
        cross=2*np.einsum("aij,j->ia",w,v)*(1+be*x)[None,:]
        xx=k+np.diag(3*q*x*x+be*g)
        A=np.block([[2*Q.T@(Hx-e[0]*np.eye(d))@Q,Q.T@cross],[cross.T@Q,xx]])
        lower=float(np.linalg.eigvalsh((A+A.T)*.5)[0])
        if lower<=stability_tol:continue
        accepted.append((f,x,v,float(e[0]),lower,gap,int(out.nit)))
    if not accepted:raise RuntimeError("no stable nondegenerate stationary embedding found within tolerance")
    _,x,v,lam,lower,gap,iterations=min(accepted,key=lambda a:a[0])
    # Fix a reproducible real phase locally; the norm constraint is included.
    v=v*np.sign(v[np.argmax(abs(v))])
    z0=H.new_tensor(np.r_[v,x,lam])
    def residual(z):
        u=z[:d];y=z[d:d+n];l=z[-1]
        a=y+.5*beta*y.square();A=H+torch.einsum("a,aij->ij",a,W)
        g=torch.einsum("i,aij,j->a",u,W,u)
        return torch.cat((2*(A@u-l*u),K@y-b+quartic*y.pow(3)+(1+beta*y)*g,(1-u@u).reshape(1)))
    F=residual(z0)
    er=float(torch.linalg.vector_norm(F[:d]).detach())/2;sr=float(torch.linalg.vector_norm(F[d:d+n]).detach())
    if er>tol or sr>tol or abs(float(F[-1].detach()))>tol:raise RuntimeError("joint KKT residual failed")
    z=z0
    attached=bool(differentiate and torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
    if attached:
        # Only a first-order implicit attachment: forward value is unchanged.
        J=torch.autograd.functional.jacobian(residual,z0,create_graph=False).detach()
        z=z0-torch.linalg.solve(J,F-F.detach())
    u=z[:d];y=z[d:d+n]
    ee=u@(H@u);es=.5*y@(K@y)-b@y+.25*(quartic*y.pow(4)).sum()
    ec=((y+.5*beta*y.square())*torch.einsum("i,aij,j->a",u,W,u)).sum()
    return NonlinearEmbeddingResult(ee+es+ec,ee,es,ec,u,y,er,sr,lower,gap,iterations,attached)

def nonlinear_sheaf_active_space(sector,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,*,delta_h=None,projected_H=None,max_dofs=512,**options):
    """Compose the existing learned sheaf with the nonlinear electronic solve.

    Tensor inputs remain in autograd. projected_H can be differentiable
    externally constructed integrals in the fixed sector; delta_h adds a
    differentiable spatial one-body correction. Both are explicit.
    """
    from .hierarchical_incidence import energetic_sheaf_quadratic
    chart=energetic_sheaf_quadratic(representation,stalk_dims,maps,metrics,weights,sources,max_dofs=max_dofs)
    K,b,off=chart["stiffness"],chart["source"],chart["offsets"]
    if set(couplings)-representation.complex.active or set(quartic)!=set(off) or set(beta)!=set(off):raise ValueError("invalid nonlinear cell support")
    W=[];q=[];be=[]
    for c,s in off.items():
        n=s.stop-s.start
        v=torch.as_tensor(couplings.get(c,K.new_zeros((n,sector.n,sector.n)))).to(K)
        t=torch.as_tensor(quartic[c]).to(K);u=torch.as_tensor(beta[c]).to(K)
        if v.shape!=(n,sector.n,sector.n) or t.shape!=(n,) or u.shape!=(n,):raise ValueError("nonlinear stalk dimension mismatch")
        W.append(sector.project_one_body(v));q.append(t);be.append(u)
    H=sector.H0.to(K) if projected_H is None else projected_H.to(K)
    if delta_h is not None:H=H+sector.project_one_body(delta_h.to(K))
    result=nonlinear_embedding(H,K,b,torch.cat(W),torch.cat(q),torch.cat(be),max_dofs=max_dofs,**options)
    return dict(result=result,energy=result.energy,stalks={c:result.stalk_state[s] for c,s in off.items()},wavefunction=sector.wavefunction(result.electronic_state),stiffness=K)


def learned_nonlinear_sheaf(sector,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,*,latent_rank,**options):
    """Compose both trainable models with a single differentiable stationary solve.

    Features and templates must be evaluated in the same physical chart;
    inactive closure cells carry no directly applied electronic operator.
    Model parameters and differentiable input descriptors remain attached.
    """
    maps,G,weights=sheaf_model(representation,sheaf_features,stalk_dims,latent_rank=latent_rank)
    W,q,beta=coupling_model(coupling_features,templates)
    if set(W)!=set(stalk_dims):raise ValueError("one learned coupling chart per stalk required")
    out=nonlinear_sheaf_active_space(sector,representation,stalk_dims,maps,G,weights,sources,
        {c:W[c] for c in representation.complex.active},q,beta,**options)
    return {**out,"maps":maps,"metrics":G,"weights":weights,"W":{c:W[c] for c in representation.complex.active},"quartic":q,"beta":beta}


def nonlinear_tensor_sheaf_active_space(source,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,*,max_stalk_dofs=512,**options):
    """Use the existing learned sheaf with the correlated tensor solver."""
    from .spinor import integral_source
    source = integral_source(source)
    from .hierarchical_incidence import energetic_sheaf_quadratic
    from .compression.variational_response import nonlinear_tensor_embedding
    chart=energetic_sheaf_quadratic(representation,stalk_dims,maps,metrics,weights,sources,max_dofs=max_stalk_dofs)
    K,b,off=chart["stiffness"],chart["source"],chart["offsets"]
    if set(couplings)-representation.complex.active or set(quartic)!=set(off) or set(beta)!=set(off):raise ValueError("invalid nonlinear coupling support")
    if representation.precision!="float64" or representation.fidelity!="dmrg" or representation.spatial_level!=0:raise ValueError("fixed float64 correlated orbital chart required")
    if set(options)&{"cap","tree"}:raise ValueError("representation owns tensor tree and rank")
    W=[];q=[];be=[]
    for c,s in off.items():
        d=s.stop-s.start
        v=torch.as_tensor(couplings.get(c,K.new_zeros((d,source.n,source.n)))).to(K)
        t=torch.as_tensor(quartic[c]).to(K);u=torch.as_tensor(beta[c]).to(K)
        if v.shape!=(d,source.n,source.n) or t.shape!=(d,) or u.shape!=(d,):raise ValueError("nonlinear stalk dimension mismatch")
        W.append(v);q.append(t);be.append(u)
    out=nonlinear_tensor_embedding(source,K,b,torch.cat(W),torch.cat(q),torch.cat(be),cap=representation.rank,tree=representation.tree,**options)
    return dict(result=out,energy=out.energy,stalks={c:out.stalk_state[s] for c,s in off.items()},tensors=out.tensors,stiffness=K)

def learned_tensor_sheaf(source,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,*,latent_rank,**options):
    maps,G,weights=sheaf_model(representation,sheaf_features,stalk_dims,latent_rank=latent_rank)
    W,q,beta=coupling_model(coupling_features,templates)
    if set(W)!=set(stalk_dims):raise ValueError("one learned coupling chart per stalk required")
    out=nonlinear_tensor_sheaf_active_space(source,representation,stalk_dims,maps,G,weights,sources,
        {c:W[c] for c in representation.complex.active},q,beta,**options)
    return {**out,"maps":maps,"metrics":G,"weights":weights,"W":{c:W[c] for c in representation.complex.active},"quartic":q,"beta":beta}
