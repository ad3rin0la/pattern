"""Differentiable spin-adapted tree variational response.

No determinant basis, global wavefunction or full tangent Hessian.
Fixed ordered binary tree, real reduced SU(2) multiplet tensors, CPU FP64.
Gauge-fixed local Grassmann charts plus normalized root coordinate.
The implicit derivative is a matrix-free adjoint on this fixed-rank
variational manifold, not the full Hilbert-space eigenstate derivative.
"""
from dataclasses import dataclass
import math
import copy
import numpy as np
import torch
from scipy.optimize import minimize,root
from scipy.sparse.linalg import LinearOperator,minres,eigsh
from .spin_tree import orbital_site,balanced
from .su2_dmrg import SU2TreeDMRG,D
from .direct_integrals import IntegralColumns,pivoted_columns,FactorHamiltonian,one_body_channels

class TensorEmbeddingFailure(RuntimeError):
    """Numerical chart failed stationarity or response audit."""

class TreeChart:
    """Local horizontal coordinates on the fixed-rank tree manifold.

    Isometrize each irrep block using QR and absorb the exact factor above.
    Q + Q_perp Z fixes the internal GL gauge; root uses a normalized
    projective chart. No orthogonality constraints in optimizer coordinates.
    Recenter at convergence to audit physical tangent stationarity.
    """
    def __init__(self,model,*,max_parameters=10000):
        self.model=model;self.records=[];self.size=0
        with torch.no_grad():
            for node in model.nodes[:-1]:
                for k,m in list(node.sectors.items()):
                    keys=[key for key in node.blocks if key[2]==k]
                    A=torch.cat([node.blocks[key].reshape(-1,m) for key in keys])
                    if A.shape[0]<m:raise ValueError("invalid bond multiplicity")
                    Q,R=torch.linalg.qr(A,mode="reduced")
                    off=0
                    for key in keys:
                        old=node.blocks[key];n=old.numel()//m
                        node.blocks[key]=Q[off:off+n].reshape(old.shape).contiguous();off+=n
                    par=node.parent;side=0 if par.left is node else 1
                    for key,old in list(par.blocks.items()):
                        if key[side]==k:par.blocks[key]=(torch.einsum("ka,abc->kbc",R,old) if side==0 else torch.einsum("kb,abc->akc",R,old))
            root=model.root
            norm=torch.sqrt(sum(v.square().sum() for v in root.blocks.values()))
            if norm<=1e-20:raise ValueError("zero tree state")
            root.blocks={k:v/norm for k,v in root.blocks.items()}
            for node in model.nodes:
                for k,m in node.sectors.items():
                    keys=[key for key in node.blocks if key[2]==k]
                    shapes=[node.blocks[key].shape for key in keys]
                    Q=torch.cat([node.blocks[key].reshape(-1,m) for key in keys])
                    if not torch.allclose(Q.T@Q,torch.eye(m,dtype=D),atol=1e-9,rtol=0):raise RuntimeError("tree gauge audit failed")
                    U=torch.linalg.qr(Q,mode="complete").Q[:,m:].contiguous()
                    p=U.shape[1]*m
                    self.records.append((node,keys,shapes,Q,U,slice(self.size,self.size+p)))
                    self.size+=p
        if self.size>max_parameters:raise ValueError("tangent parameter budget exceeded")
    def install(self,z):
        for node,keys,shapes,Q,U,s in self.records:
            A=Q+U@z[s].reshape(U.shape[1],Q.shape[1])
            off=0
            for key,shape in zip(keys,shapes):
                n=math.prod(shape[:-1])
                node.blocks[key]=A[off:off+n].reshape(shape);off+=n

@dataclass(frozen=True)
class TensorEmbeddingResult:
    energy:torch.Tensor
    electronic_energy:torch.Tensor
    sheaf_energy:torch.Tensor
    coupling_energy:torch.Tensor
    stalk_state:torch.Tensor
    tensors:dict
    electronic_residual:float
    stalk_residual:float
    tangent_parameters:int
    stability_minimum:float|None
    differentiable:bool
    iterations:int
    model:object
    integral_error_bound:float
    diagnostics:dict

class _ImplicitAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,residual,action,rtol,maxiter):
        ctx.action=action;ctx.rtol=rtol;ctx.maxiter=maxiter
        return torch.zeros_like(residual)
    @staticmethod
    def backward(ctx,cotangent):
        g=cotangent.detach().numpy()
        if not np.any(g):return torch.zeros_like(cotangent),None,None,None
        A=LinearOperator((len(g),len(g)),matvec=ctx.action,dtype=np.float64)
        v,info=minres(A,g,rtol=ctx.rtol*.1,maxiter=ctx.maxiter)
        err=np.linalg.norm(A@v-g)/max(np.linalg.norm(g),1e-30)
        if info or not np.isfinite(err) or err>ctx.rtol:raise RuntimeError("tensor embedding adjoint residual failed")
        return -torch.from_numpy(v),None,None,None

def nonlinear_tensor_embedding(source,K,b,W,quartic,beta,*,target,tree=None,cap=2,warm_model=None,native_kernel=None,
                               delta_h=None,initial=None,seed=0,warm_sweeps=4,max_iterations=500,tol=1e-7,
                               response_tol=1e-7,stability_tol=1e-9,stability=True,differentiate=True,
                               max_parameters=10000,max_response_iterations=1000,max_stability_iterations=500,
                               integral_tol=1e-10,operator_tol=1e-12,max_operator_error=1e-6,
                               max_operator_elements=10000000,local_elements=2000000,local_limit=512,sector_caps=None,max_recharts=3,max_polish_parameters=64,exact_pairs=False,max_exact_pairs=21):
    """Joint nonlinear energy on correlated SU(2) tree tensors and stalks.

    Baseline ERIs are factorized into bounded density-channel MPO components.
    Coupling MPO uses fixed channels, including zero coefficients, so
    parameter derivatives are not lost at a sparsity change. All numerical
    expectations use local tree environments. Optional native weighted
    sweeps initialize the same fixed chart; the differentiable path uses
    PyTorch local contractions, not differentiating the compiled C++ solver.

    Convergence is a variational tangent-gradient audit, NOT a full
    electronic eigenresidual. Rank-deficient/unstable response branches
    are rejected when differentiation is requested. Fixed geometry/orbital
    basis; delta_h is a differentiable one-body correction. ERI factors
    and their selected ranks are frozen. No claim of global optimality.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    if not isinstance(source,IntegralColumns):raise TypeError("IntegralColumns required")
    n=source.n;d=b.numel()
    ts=(K,b,W,quartic,beta)
    if any(not isinstance(t,torch.Tensor) or t.device.type!="cpu" or t.dtype!=D or t.is_complex() or not torch.isfinite(t).all() for t in ts):raise ValueError("finite CPU real float64 tensors required")
    if n<2 or d<1 or K.shape!=(d,d) or b.shape!=(d,) or W.shape!=(d,n,n) or quartic.shape!=(d,) or beta.shape!=(d,) or (quartic<=0).any():raise ValueError("invalid embedding shapes")
    if not torch.allclose(K,K.T,atol=1e-12,rtol=0) or not torch.allclose(W,W.mT,atol=1e-12,rtol=0) or int(torch.linalg.cholesky_ex(K.detach())[1]):raise ValueError("SPD stiffness and Hermitian coupling required")
    if delta_h is None:delta_h=torch.zeros_like(source.h)
    if delta_h.shape!=(n,n) or delta_h.dtype!=D or delta_h.device.type!="cpu" or not torch.isfinite(delta_h).all() or not torch.allclose(delta_h,delta_h.T,atol=1e-12,rtol=0):raise ValueError("invalid differentiable one-body correction")
    if source.h.requires_grad:raise ValueError("pass differentiable integrals via delta_h; frozen baseline required")
    if min(cap,max_iterations,max_parameters,max_response_iterations,max_stability_iterations,max_recharts)<1 or warm_sweeps<0 or max_polish_parameters<0 or not all(math.isfinite(t) and t>0 for t in (tol,response_tol,stability_tol,max_operator_error)):raise ValueError("invalid solver controls")
    if len(target)!=3 or any(not isinstance(v,int) for v in target):raise ValueError("integer target required")
    N,S,M=target
    if not 0<N<=2*n or S<abs(M) or S>min(N,2*n-N) or (S-M)%2 or (N-S)%2:raise ValueError("invalid spin sector")
    from .spin_tree import leaves
    tree=balanced(range(n)) if tree is None else tree
    if tuple(leaves(tree))!=tuple(range(n)):raise ValueError("differentiable MPO path requires ordered leaves")
    with torch.no_grad():
        if exact_pairs:
            from .direct_integrals import exact_pair_components
            parts,report=exact_pair_components(source,max_pairs=max_exact_pairs,max_elements=local_elements,max_total_elements=max_operator_elements)
        else:
            density=pivoted_columns(source,tol=integral_tol)
            parts,report=FactorHamiltonian(density,rounding_tol=operator_tol,max_elements=local_elements,max_total_elements=max_operator_elements).build()
    bound=report["integral_operator_bound"]+report["mpo_operator_bound"]
    if bound>max_operator_error:raise ValueError("baseline MPO error budget exceeded")
    x0=torch.linalg.solve(K.detach(),b.detach()) if initial is None else torch.as_tensor(initial,dtype=D)
    if x0.shape!=(d,) or not torch.isfinite(x0).all():raise ValueError("invalid initial stalks")
    with torch.no_grad():
        if warm_model is not None:
            if warm_model.tree!=tree or warm_model.target!=tuple(target) or warm_model.cap!=cap:raise ValueError("warm model chart mismatch")
            model=copy.deepcopy(warm_model)
        elif native_kernel is not None:
            from .weighted_complementary import WeightedSU2
            model=WeightedSU2([orbital_site()]*n,tree,target,cap,seed=seed,native_kernel=native_kernel,local_limit=local_limit,local_elements=local_elements,sector_caps=sector_caps)
        else:model=SU2TreeDMRG([orbital_site()]*n,tree,target,cap,seed=seed,local_limit=local_limit,local_elements=local_elements,sector_caps=sector_caps)
        if native_kernel is not None and warm_sweeps and warm_model is None:
            # Only native warm start uses the complementary Hamiltonian.
            shift=delta_h.detach()+torch.einsum("a,aij->ij",x0+.5*beta.detach()*x0.square(),W.detach())
            eff=IntegralColumns(source.h+shift,source.diagonal,source.column,source.constant)
            model.history=[];model.sweep(eff,sweeps=warm_sweeps,tolerance=tol*.01)
    # A local eigensolve avoids the projective chart's near-orthogonal
    # starting-state singularity. Use the exact same factorized operator
    # components as the differentiable objective, not a different Hamiltonian.
    @torch.no_grad()
    def relax_blocks(x,nsweeps):
        shift=delta_h.detach()+torch.einsum("a,aij->ij",x+.5*beta.detach()*x.square(),W.detach())
        ops=(*parts,one_body_channels(shift))
        for _ in range(nsweeps):
            for node in (*model.nodes,*reversed(model.nodes)):
                cores={id(v):model._core(v) for v in model.nodes}
                B=model._core(node,True)
                Nmat=model._matrix(node,model.identity,cores,B)
                Hmat=sum((model._matrix(node,p,cores,B) for p in ops),torch.zeros_like(Nmat))
                if not torch.allclose(Hmat,Hmat.T,atol=1e-9,rtol=1e-8):raise TensorEmbeddingFailure("non-Hermitian local embedding operator")
                ev,U=torch.linalg.eigh((Nmat+Nmat.T)*.5)
                keep=ev>max(1e-16,float(ev[-1])*1e-12)
                if not keep.any():raise TensorEmbeddingFailure("singular local tensor norm")
                Q=U[:,keep]/ev[keep].sqrt()
                _,V=torch.linalg.eigh(Q.T@((Hmat+Hmat.T)*.5)@Q)
                v=Q@V[:,0];offset=0
                for key,t in node.blocks.items():
                    node.blocks[key]=v[offset:offset+t.numel()].reshape(t.shape).clone()
                    offset+=t.numel()
        cores={id(v):model._core(v) for v in model.nodes}
        norm=model._norm(cores)
        moments=torch.stack([model._mpo_env(one_body_channels(w.detach()).cores,cores)/norm for w in W])
        return moments
    def relax_stalk(x,g):
        k,load,q,be=(t.detach().numpy() for t in (K,b,quartic,beta));g=g.numpy()
        def obj(y):
            return (.5*y@k@y-load@y+.25*np.dot(q,y**4)+np.dot(y+.5*be*y*y,g),
                    k@y-load+q*y**3+(1+be*y)*g)
        out=minimize(obj,x.numpy(),jac=True,method="BFGS",options={"gtol":tol*.05,"maxiter":max_iterations})
        y=out.x
        if np.linalg.norm(obj(y)[1])>tol*.1:
            r=root(lambda z:obj(z)[1],y,jac=lambda z:k+np.diag(3*q*z*z+be*g),tol=min(1e-10,tol*.01))
            if np.linalg.norm(obj(r.x)[1])<np.linalg.norm(obj(y)[1]) and obj(r.x)[0]<=obj(y)[0]+1e-13:y=r.x
        if not np.isfinite(y).all() or obj(y)[0]>obj(x.numpy())[0]+1e-12:raise TensorEmbeddingFailure("stalk block descent failed")
        return torch.from_numpy(y.copy())
    # Bound the full-channel coupling MPO before construction.
    if 16*n*(4*n+2)**2>max_operator_elements:raise ValueError("one-body channel workspace cap exceeded")
    # Warm start by reciprocal block minimization for every backend.
    # The local dense Ritz workspace is independently capped by _core.
    if warm_sweeps:
        for _ in range(warm_sweeps):
            g=relax_blocks(x0,1);x0=relax_stalk(x0,g)
    chart=TreeChart(model,max_parameters=max_parameters)
    def energy(z,params,chart,details=False):
        K,b,W,q,be,dh=params
        chart.install(z[:chart.size]);x=z[chart.size:]
        cores={id(v):model._core(v) for v in model.nodes}
        norm=model._norm(cores)
        if not torch.isfinite(norm) or norm<=1e-24:raise RuntimeError("invalid variational tree norm")
        def expectation(mpo):return model._mpo_env(mpo.cores,cores)/norm
        ee=sum((expectation(p) for p in parts),norm.new_zeros(()))
        ec=expectation(one_body_channels(torch.einsum("a,aij->ij",x+.5*be*x.square(),W),fixed_channels=True))
        # Keep zero coefficients differentiable for the external perturbation.
        if dh.requires_grad or bool(torch.any(dh!=0)):ee=ee+expectation(one_body_channels(dh,fixed_channels=True))
        es=.5*x@(K@x)-b@x+.25*(q*x.pow(4)).sum()
        return (ee,es,ec) if details else ee+es+ec
    params=(K,b,W,quartic,beta,delta_h);frozen=tuple(t.detach() for t in params)
    z0=torch.cat((torch.zeros(chart.size,dtype=D),x0.detach()))
    def objective(y):
        with torch.enable_grad():
            z=torch.tensor(y,dtype=D,requires_grad=True)
            E=energy(z,frozen,chart);g=torch.autograd.grad(E,z)[0]
            if not torch.isfinite(E) or not torch.isfinite(g).all():raise RuntimeError("nonfinite variational state")
            return float(E.detach()),g.detach().numpy()
    iterations=0
    for rechart in range(max_recharts):
        opt=minimize(objective,z0.numpy(),jac=True,method="L-BFGS-B",options={"gtol":tol*.02,"ftol":1e-15,"maxiter":max_iterations,"maxls":50})
        iterations+=int(opt.nit)
        with torch.no_grad():
            zopt=torch.from_numpy(opt.x);chart.install(zopt[:chart.size])
            for node in model.nodes:node.blocks={k:v.detach().clone() for k,v in node.blocks.items()}
        chart=TreeChart(model,max_parameters=max_parameters)
        z0=torch.cat((torch.zeros(chart.size,dtype=D),zopt[len(zopt)-d:]))
        _,g=objective(z0.numpy())
        if np.linalg.norm(g[:chart.size])<=tol and np.linalg.norm(g[chart.size:])<=tol:break
        # Polish a stalled quasi-Newton solve with matrix-free trust-region
        # Newton steps in the recentered chart. Never relax audit tolerance.
        def hessp(y,v):
            with torch.enable_grad():
                z=torch.tensor(y,dtype=D,requires_grad=True)
                E=energy(z,frozen,chart)
                G=torch.autograd.grad(E,z,create_graph=True)[0]
                return torch.autograd.grad(G,z,torch.as_tensor(v,dtype=D))[0].detach().numpy()
        origin=z0.numpy().copy();e0,g0=objective(origin)
        polish=minimize(objective,origin,jac=True,hessp=hessp,method="trust-ncg",
            options={"gtol":tol*.02,"maxiter":max_iterations,"initial_trust_radius":.25})
        iterations+=int(polish.nit)
        ep,gp=objective(polish.x)
        if np.isfinite(ep) and ep<=e0+1e-13 and np.linalg.norm(gp)<np.linalg.norm(g0):
            origin=polish.x.copy();e0,g0=ep,gp
        # Small-chart root polishing is a bounded tangent-space operation,
        # never a determinant Hessian. Accept only actual residual decrease
        # and no material energy increase.
        if len(origin)<=max_polish_parameters and np.linalg.norm(g0)>tol*.1:
            def jac(y):
                return np.column_stack([hessp(y,v) for v in np.eye(len(y))])
            rr=root(lambda y:objective(y)[1],origin,jac=jac,tol=min(1e-10,tol*.01))
            ee,gg=objective(rr.x)
            if np.isfinite(ee) and ee<=e0+1e-13 and np.linalg.norm(gg)<np.linalg.norm(g0):origin=rr.x.copy()
        with torch.no_grad():
            v=torch.from_numpy(origin);chart.install(v[:chart.size])
            for node in model.nodes:node.blocks={k:t.detach().clone() for k,t in node.blocks.items()}
        chart=TreeChart(model,max_parameters=max_parameters)
        z0=torch.cat((torch.zeros(chart.size,dtype=D),v[len(v)-d:]))
        _,g=objective(z0.numpy())
        if np.linalg.norm(g[:chart.size])<=tol and np.linalg.norm(g[chart.size:])<=tol:break
    z=z0.requires_grad_(True)
    attached=bool(differentiate and torch.is_grad_enabled() and any(t.requires_grad for t in params))
    with torch.enable_grad():
        E=energy(z,params if attached else frozen,chart)
        grad=torch.autograd.grad(E,z,create_graph=attached or stability,retain_graph=True)[0]
        er=float(torch.linalg.vector_norm(grad[:chart.size]).detach());sr=float(torch.linalg.vector_norm(grad[chart.size:]).detach())
        if max(er,sr)>tol:raise TensorEmbeddingFailure(f"tensor variational stationarity failed: electronic={er:g}, stalk={sr:g}")
        actions=0
        def action(v):
            nonlocal actions
            actions+=1
            with torch.enable_grad():
                return torch.autograd.grad(grad,z,torch.as_tensor(v,dtype=D),retain_graph=True)[0].detach().numpy()
        lower=None
        if stability or attached:
            A=LinearOperator((len(z),len(z)),matvec=action,dtype=np.float64)
            if len(z)==1:lower=float(action(np.ones(1))[0])
            else:
                from scipy.sparse.linalg import ArpackNoConvergence
                try:ev,U=eigsh(A,k=1,which="SA",tol=min(1e-7,stability_tol*.1),maxiter=max_stability_iterations,v0=np.linspace(1.,2.,len(z)))
                except ArpackNoConvergence as exc:raise TensorEmbeddingFailure("tangent stability iteration budget exceeded") from exc
                lower=float(ev[0]);r=np.linalg.norm(A@U[:,0]-lower*U[:,0])
                if r>max(1e-7,abs(lower)*1e-5):raise TensorEmbeddingFailure("tangent stability Ritz residual failed")
            if lower<=stability_tol:raise TensorEmbeddingFailure("unstable or rank-singular tangent; refine chart before response")
        zfinal=z.detach()
        if attached:zfinal=zfinal+_ImplicitAdjoint.apply(grad,action,response_tol,max_response_iterations)
        ee,es,ec=energy(zfinal,params if attached else frozen,chart,details=True)
        norm=model._norm();tensors={node.tree:{k:v/torch.sqrt(norm) if node is model.root else v for k,v in node.blocks.items()} for node in model.nodes}
        # Return detached restart model and live differentiable tensors.
        for node in model.nodes:node.blocks={k:v.detach().clone() for k,v in tensors[node.tree].items()}
    return TensorEmbeddingResult(ee+es+ec,ee,es,ec,zfinal[chart.size:],tensors,er,sr,chart.size,lower,attached,iterations,model,bound,
        dict(orbitals=n,rank=cap,tree=tree,operator_components=len(parts),operator_elements=report["elements"],stability_matvecs=actions,determinant_reconstruction=False,optimizer_message=str(opt.message),warm_block_sweeps=warm_sweeps,stationarity_tolerance=tol,exact_pairs=bool(exact_pairs)))


@torch.no_grad()
def tensor_tree_overlap(a,b):
    """Normalized real overlap between ordered trees of possibly unequal ranks.
    Different tree topologies require transport first; never densify.
    """
    if a.tree!=b.tree or a.target!=b.target or a.sites!=b.sites:raise ValueError("incompatible tree overlap")
    def visit(u,v):
        if u.leaf is not None:return u.leaf.T@v.leaf
        L=visit(u.left,v.left);R=visit(u.right,v.right)
        return torch.einsum("ab,cd,ace,bdf->ef",L,R,a._core(u),b._core(v))
    norm=torch.sqrt(a._norm()*b._norm())
    if norm<=1e-24:raise ValueError("zero norm in overlap")
    return float((visit(a.root,b.root).reshape(())/norm).clamp(-1.,1.))
