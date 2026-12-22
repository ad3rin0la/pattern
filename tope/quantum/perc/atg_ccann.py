"""ATG-CCANN: shared hyperedge channels, exact operator compilation and
degree-resolved scalar hyperspherical messages.

Arithmetic-geometric cost is a planning surrogate for continuous features,
not the planar shared-index lower-bound theorem. K labels denote invariant
spectral descriptors, not full SO(d) irreps or electronic wavefunctions.
All energy units follow the trained reference; positions use caller units.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import torch
from torch import nn
from .adaptive_complex import AdaptiveComplex
from .hyperspherical import invariant_stalk


def exact_operator_basis(columns, *, max_entries=100000):
    """Exact rational dependency elimination on structural operator columns.

    Input columns: sparse dictionaries {hashable operator-word: rational}.
    Return independent original column indices and rational coordinates C
    satisfying columns[j] = sum_i columns[pivots[i]] * C[i][j].
    Only explicit integer/Fraction coefficients accepted; never rationalize
    learned floating weights. Sparse elimination is budgeted, offline.
    """
    if sum(len(c) for c in columns)>max_entries:
        raise ValueError("structural inventory budget exceeded")
    pivots=[]; echelon=[]; coordinates=[]
    for j,col in enumerate(columns):
        if any(not isinstance(v,(int,Fraction)) for v in col.values()):
            raise TypeError("exact integer or Fraction coefficients required")
        v={k:Fraction(a) for k,a in col.items() if a}
        coeff=[Fraction(0)]*len(pivots)
        for key,row,relation in echelon:
            a=v.get(key,Fraction(0))
            if not a:continue
            for i,b in enumerate(relation):coeff[i]+=a*b
            for k,b in row.items():
                t=v.get(k,Fraction(0))-a*b
                if t:v[k]=t
                elif k in v:del v[k]
        if v:
            key=next(iter(v));a=v[key]
            relation=[-b/a for b in coeff]+[1/a]
            echelon.append((key,{k:b/a for k,b in v.items()},relation))
            pivots.append(j)
            coeff=[Fraction(0)]*(len(pivots)-1)+[Fraction(1)]
        coordinates.append(coeff)
        if (sum(len(row)+len(rel) for _,row,rel in echelon)
            +len(pivots)*len(columns)>max_entries):
            raise ValueError("exact elimination workspace budget exceeded")
    C=tuple(tuple(c[i] if i<len(c) else Fraction(0) for c in coordinates)
            for i in range(len(pivots)))
    return tuple(pivots),C


def compiled_linear_messages(columns,features,operators,*,max_entries=100000,method="exact"):
    """Evaluate each independent structural operator once.

    features[j] is the source for operator j; operators[i] is the matrix
    for original column i in the SAME frames. Caller must guarantee that
    structural words faithfully describe these linear maps. An exact
    identity of words is not an identity of nonlinear messages.
    """
    if not columns or features.ndim<2 or len(columns)!=len(features) or len(operators)!=len(columns):
        raise ValueError("message inventory mismatch")
    if method == "modular":
        from .arithmetic.exact import discover_dependencies
        cert=discover_dependencies(columns,max_entries=max_entries)
        pivots,C=cert.pivots,cert.coordinates
    elif method == "exact":
        pivots,C=exact_operator_basis(columns,max_entries=max_entries)
    else:
        raise ValueError("unknown dependency discovery method")
    if not pivots:
        return operators[0]@(features.sum(dim=0)*0)
    # Preserve live feature and operator gradients; C is structural.
    A=features.new_tensor([[float(x) for x in row] for row in C])
    grouped=torch.einsum("ij,j...->i...",A,features)
    return sum((operators[j]@grouped[i] for i,j in enumerate(pivots)))


@dataclass(frozen=True)
class MessagePlan:
    nsites: int
    cells: tuple
    active: tuple
    source: tuple
    target: tuple
    face_source: tuple
    face_target: tuple
    # Number of identical unsigned linear vertex-to-cell Hasse paths.
    # Collapsing uses normalized path weights; nonlinear paths are distinct.
    path_multiplicity: tuple

    @classmethod
    def build(cls,complex):
        if not isinstance(complex,AdaptiveComplex):raise TypeError("AdaptiveComplex required")
        cells=tuple(sorted(complex.closure,key=lambda c:(len(c),c)))
        index={c:i for i,c in enumerate(cells)}
        active=tuple(index[c] for c in cells if c in complex.active)
        s=[];t=[];f=[];g=[]
        for j in active:
            c=cells[j]
            for i in c:s.append(i);t.append(j)
            if len(c)>1:
                for i in range(len(c)):
                    f.append(index[c[:i]+c[i+1:]]);g.append(j)
        return cls(complex.nsites,cells,active,tuple(s),tuple(t),tuple(f),tuple(g),
                   tuple(math.factorial(len(cells[j])-1) for j in t))

    def indices(self,device):
        return tuple(torch.tensor(v,dtype=torch.long,device=device) for v in
                     (self.active,self.source,self.target,self.face_source,self.face_target))


def smoothstep(x):
    t=x.clamp(0,1)
    return t.pow(3)*(10-15*t+6*t.square())


def shared_geometry(positions,masses,plan,kmax,r_on,r_off):
    """Live invariant spectral features, compact cell gates, and smooth
    RMS pair-distance cost. RMS is a 3D surrogate, not convex-hull width.
    Closure-only cells have zero physical gates.
    """
    active=set(plan.active)
    spectra=[];gate=[];cost=[]
    for j,c in enumerate(plan.cells):
        x=positions[list(c)]
        spectra.append(invariant_stalk(x,masses[list(c)],kmax))
        if len(c)==1:
            a=x.sum()*0
            gate.append(a+1);cost.append(a)
        else:
            i,k=torch.triu_indices(len(c),len(c),1,device=x.device)
            d2=(x[i]-x[k]).square().sum(-1)
            w=(1-smoothstep((d2-r_on**2)/(r_off**2-r_on**2))).prod()
            gate.append(w if j in active else w*0)
            cost.append((d2.mean()+1e-12).sqrt())
    return torch.stack(spectra),torch.stack(gate),torch.stack(cost)


def spectral_mask(degrees,allowed_changes):
    """Explicit scalar spectral channel selection, caller-defined.
    A K label alone does not establish an SO(3) or SO(d) intertwiner.
    """
    delta=degrees[:,None]-degrees[None,:]
    mask=torch.zeros_like(delta,dtype=torch.bool)
    for k in allowed_changes:mask=mask|(delta==k)
    return mask


def shared_frames(raw):
    """Independent orthogonal latent frames per K block; matrix exponential
    is smooth. All cells share the same retained latent dimension.
    """
    return torch.matrix_exp(raw-raw.mT)


def transport_frames(U,source,target,x):
    """Blockwise compatible transport U_b U_a^T, never mixes K blocks."""
    return (U[target]@(U[source].mT@x[...,None])).squeeze(-1)


def sheaf_action(x,metric,weights,source,target):
    """Matrix-free SPD stiffness in a common latent chart.
    E=1/2 sum metric*x^2 - b*x +1/2 sum w||x_b-x_a||^2.
    Each edge is counted once. Frames are decoded after solving.
    """
    y=metric*x
    if len(source):
        d=(x[target]-x[source])*weights
        y=y.index_add(0,target,d).index_add(0,source,-d)
    return y


def _cg(metric,b,weights,source,target,tol,maxiter):
    with torch.no_grad():
        m=metric.detach();rhs=b.detach();w=weights.detach()
        d=m.clone()
        if len(source):
            d=d.index_add(0,source,w).index_add(0,target,w)
        x=torch.zeros_like(rhs);r=rhs.clone();z=r/d;p=z.clone()
        rz=(r*z).sum();scale=max(1.,float(rhs.norm()))
        it=0
        for it in range(maxiter):
            if float(r.norm())<=tol*scale:break
            Ap=sheaf_action(p,m,w,source,target)
            den=(p*Ap).sum()
            if not bool(den>0):raise RuntimeError("nonpositive CG curvature")
            a=rz/den;x=x+a*p;r=r-a*Ap
            z=r/d;new=(r*z).sum()
            if float(r.norm())<=tol*scale:break
            p=z+(new/rz)*p;rz=new
        residual=float((sheaf_action(x,m,w,source,target)-rhs).norm())/scale
        if not math.isfinite(residual) or residual>tol:
            raise RuntimeError("ATG sheaf stationarity failed: "+str(residual))
    return x,residual,it+1


class _ImplicitSheaf(torch.autograd.Function):
    """Implicit adjoint of Kx=b, with differentiable adjoint solve.
    No unrolled CG tape; higher derivatives follow the same fixed chart.
    """
    @staticmethod
    def forward(ctx,metric,b,weights,source,target,tol,maxiter):
        x,res,it=_cg(metric,b,weights,source,target,tol,maxiter)
        ctx.save_for_backward(metric,weights,source,target,x)
        ctx.tol=tol;ctx.maxiter=maxiter
        diagnostics=b.new_tensor([res,it])
        ctx.mark_non_differentiable(diagnostics)
        return x,diagnostics

    @staticmethod
    def backward(ctx,grad_x,grad_diag):
        metric,weights,source,target,x=ctx.saved_tensors
        if grad_x is None:
            return None,None,None,None,None,None,None
        y,_=_ImplicitSheaf.apply(metric,grad_x,weights,source,target,ctx.tol,ctx.maxiter)
        edge=-(y[target]-y[source])*(x[target]-x[source])
        return -x*y,y,edge,None,None,None,None


def stationary_sheaf(metric,b,weights,source,target,*,tol=1e-9,maxiter=500):
    """Matrix-free SPD solve and differentiable stationary energy.
    Implicit adjoint supports force training on a fixed smooth chart.
    Every forward/adjoint solve independently audits its residual.
    """
    if (metric.shape!=b.shape or weights.shape!=(len(source),*b.shape[1:])
        or not torch.isfinite(metric).all() or not torch.isfinite(b).all() or not torch.isfinite(weights).all()
        or (metric.detach()<=0).any() or (weights.detach()<0).any()):
        raise ValueError("positive metric and nonnegative strengths required")
    if tol<=0 or maxiter<1:raise ValueError("invalid CG controls")
    x,diag=_ImplicitSheaf.apply(metric,b,weights,source,target,tol,maxiter)
    energy=-.5*(b*x).sum()
    return energy,x,float(diag[0]),int(diag[1])


class ATGCCANN(nn.Module):
    """Shared hyperedge CP messages + compatible spectral sheaf.

    Site features are invariant scalars. K=0 and even K descriptor
    channels are explicitly separated; no claim of full equivariance for
    arbitrary vector/spin inputs. Physical gates and rank gates are C2.
    The variational latent chart is common to every cell and has a strictly
    positive metric. A scalar energy is differentiated for forces.
    """
    def __init__(self,width=32,rank=8,kmax=6,*,r_on=4.,r_off=5.,
                 cost_scale=.05,metric_floor=.1):
        super().__init__()
        if min(width,rank)<1 or kmax<0 or kmax%2 or not 0<=r_on<r_off or cost_scale<0 or metric_floor<=0:
            raise ValueError("invalid ATG dimensions or controls")
        self.width=width;self.rank=rank;self.kmax=kmax;self.sectors=kmax//2+1
        self.r_on=r_on;self.r_off=r_off;self.cost_scale=cost_scale;self.metric_floor=metric_floor
        self.project=nn.Linear(width,self.sectors*rank)
        self.geo=nn.Linear(2,self.sectors*rank)
        self.importance=nn.Linear(width+2,self.sectors*rank)
        self.metric=nn.Linear(width+2,self.sectors*rank)
        self.frames=nn.Linear(2,self.sectors*rank*rank)
        self.atomic=nn.Linear(width,1)
        self.readout=nn.Parameter(torch.zeros(self.sectors,rank))
        self.strength=nn.Parameter(torch.zeros(self.sectors))
        self.double()

    def forward(self,features,positions,masses,plan,*,angular_caps=None,
                rank_caps=None,adaptive=True,baseline=None,tol=1e-9,maxiter=500):
        if not isinstance(plan,MessagePlan) or features.shape!=(plan.nsites,self.width) or positions.shape!=(plan.nsites,3):
            raise ValueError("site feature or geometry mismatch")
        if features.dtype!=torch.double or positions.dtype!=torch.double:
            raise ValueError("FP64 reference required")
        if features.device!=positions.device or not torch.isfinite(features).all() or not torch.isfinite(positions).all():
            raise ValueError("common finite feature and geometry chart required")
        m=torch.as_tensor(masses).to(positions)
        if m.shape!=(plan.nsites,) or not torch.isfinite(m).all() or (m<=0).any():raise ValueError("positive masses required")
        active,s,t,f,g=plan.indices(positions.device)
        spec,w,cost=shared_geometry(positions,m,plan,self.kmax,self.r_on,self.r_off)
        n=len(plan.cells);shape=(n,self.sectors,self.rank)
        # Exact source/target incidence is compiled once. Site projection
        # occurs once per atom and is reused across all hyperedges.
        z=torch.tanh(self.project(features)).reshape(plan.nsites,self.sectors,self.rank)
        # Direct shared CP product (no pairwise message inventory).
        # Multiplicity axes are shared across all participants.
        product=z.new_zeros(shape)
        groups={}
        for j in plan.active:
            groups.setdefault(len(plan.cells[j]),[]).append(j)
        for order,ids in groups.items():
            atoms=torch.tensor([plan.cells[j] for j in ids],device=z.device,dtype=torch.long)
            dest=torch.tensor(ids,device=z.device,dtype=torch.long)
            # One genuinely multilinear CP product; no constant/partial
            # products introduced. Lower orders belong to separate cells.
            product=product.index_copy(0,dest,z[atoms].prod(dim=1))
        counts=torch.bincount(t,minlength=n).clamp_min(1).to(z)
        pooled=features.new_zeros((n,self.width)).index_add(0,t,features[s])/counts[:,None]
        # Scalar invariant spectrum: K=0 constant, K>=2 even harmonics.
        # Radius enters a separate radial descriptor.
        spectral=spec[:,1:]
        radial=torch.stack((torch.log1p(spec[:,0]),torch.log1p(cost)),dim=-1)
        context=torch.cat((pooled,radial),dim=-1)
        raw=self.importance(context).reshape(shape)-self.cost_scale*cost[:,None,None]
        gate=smoothstep((raw+1)/2) if adaptive else torch.ones_like(raw)
        gate=torch.cat((torch.ones_like(gate[...,:1]),gate[...,1:].cumprod(-1)),dim=-1)
        degrees=2*torch.arange(self.sectors,device=z.device)
        if angular_caps is not None:
            cap=torch.as_tensor(angular_caps,device=z.device)
            if cap.shape!=(n,) or (cap<0).any() or (cap>self.kmax).any():raise ValueError("angular cap mismatch")
            gate=gate*(degrees[None,:,None]<=cap[:,None,None])
        if rank_caps is not None:
            cap=torch.as_tensor(rank_caps,device=z.device)
            if cap.shape!=(n,self.sectors) or (cap<1).any() or (cap>self.rank).any():raise ValueError("rank cap mismatch")
            gate=gate*(torch.arange(self.rank,device=z.device)[None,None,:]<cap[...,None])
        # Scalar spectral sectors share one latent chart. No arbitrary
        # off-diagonal angular maps are introduced in the core transport.
        local=product*spectral[...,None]+self.geo(radial).reshape(shape)*spectral[...,None]
        source=w[:,None,None]*gate*local
        metric=torch.nn.functional.softplus(self.metric(context).reshape(shape))+self.metric_floor
        # Only active cofaces couple; closure-only cells have zero load.
        # Full latent space is retained for a stationary smooth chart.
        strength=torch.nn.functional.softplus(self.strength)
        edge_weights=w[g,None,None]*strength[None,:,None]*gate[g]*gate[f]
        Es,x,residual,iterations=stationary_sheaf(metric,source,edge_weights,f,g,tol=tol,maxiter=maxiter)
        U=shared_frames(self.frames(radial).reshape(n,self.sectors,self.rank,self.rank))
        decoded=(U@x[...,None]).squeeze(-1)
        # Shared hyperedge broadcast in the common latent chart, then decode
        # at each site; count every active cell only once per participant.
        site_latent=x.new_zeros((plan.nsites,self.sectors,self.rank)).index_add(0,s,w[t,None,None]*gate[t]*x[t])
        site_states=(U[:plan.nsites]@site_latent[...,None]).squeeze(-1)
        # Es is a stationary response energy. Any additional x-dependent
        # variational term must be included in the stationary objective.
        extra=self.atomic(features).sum()+(source*self.readout).sum()
        if baseline is not None:extra=extra+baseline(positions)
        E=extra+Es
        transmitted=(gate.detach()!=0).sum(-1)
        report=dict(energy=E,sheaf_energy=Es,states=decoded,site_states=site_states,latent=x,frames=U,
                    source=source,metric=metric,edge_weights=edge_weights,extra_energy=extra,
                    gates=gate,spectral_features=spec,
                    cell_weights=w,residual=residual,iterations=iterations,
                    geometric_cost=(cost[:,None,None]*gate*w[:,None,None]).sum(),
                    active_coefficients=int((transmitted*(w.detach()!=0)[:,None]).sum()),
                    incidence_count=len(s),hasse_count=len(f),
                    uncompiled_linear_path_count=sum(plan.path_multiplicity),
                    # Actual tensor contractions above are dense in cap rank.
                    allocated_coefficients=n*self.sectors*self.rank)
        return report

    def energy_forces(self,features,positions,masses,plan,*,create_graph=False,**options):
        if not positions.requires_grad:positions=positions.detach().requires_grad_(True)
        out=self(features,positions,masses,plan,**options)
        force=-torch.autograd.grad(out["energy"],positions,create_graph=create_graph)[0]
        return out,force


def planar_index_cost(points,alphabet_size):
    """Half perimeter of planar convex hull times log2(alphabet size).
    Exact geometric expression from the shared-index model, evaluated
    numerically. Singleton cost=0, segment half-perimeter=length.
    Offline diagnostic only; not the learned continuous-message penalty.
    """
    from scipy.spatial import ConvexHull
    import numpy as np
    p=np.unique(np.asarray(points,dtype=float),axis=0)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("nonempty finite planar point set required")
    if not isinstance(alphabet_size,int) or alphabet_size<1:
        raise ValueError("positive integer alphabet size required")
    if len(p)==1:return 0.
    if np.linalg.matrix_rank(p-p[0])<2:
        width=max(np.linalg.norm(a-b) for a in p for b in p)
    else:width=ConvexHull(p).area/2
    return float(width*math.log2(alphabet_size))


class ATGPhysicalCCANN(nn.Module):
    """PhysicalCCANN-style atomic embedding and energy/force interface.
    Optional electronic/modal scalar features enter through a shared lift.
    Nonperiodic fixed active-cell chart; external baseline in same units.
    """
    def __init__(self,width=32,rank=8,kmax=6,*,modal_width=0,fidelities=4,**options):
        super().__init__()
        if modal_width<0 or fidelities<1:raise ValueError("invalid feature controls")
        self.atoms=nn.Embedding(119,width)
        self.fidelity=nn.Embedding(fidelities,width)
        self.context=nn.Linear(2,width)
        self.modal=nn.Linear(modal_width,width,bias=False) if modal_width else None
        self.core=ATGCCANN(width,rank,kmax,**options)
        self.double()

    def forward(self,z,positions,masses,plan,*,fidelity=0,charge=0.,spin=0.,modal=None,**options):
        if z.dtype!=torch.long or z.shape!=(plan.nsites,) or (z<1).any() or (z>118).any():
            raise ValueError("atomic number vector required")
        if not 0<=fidelity<self.fidelity.num_embeddings:raise ValueError("invalid fidelity")
        h=self.atoms(z)+self.fidelity.weight[fidelity]+self.context(positions.new_tensor([charge,spin]))
        if self.modal is not None:
            if modal is None or modal.shape!=(len(z),self.modal.in_features):raise ValueError("modal input required")
            h=h+self.modal(modal)
        elif modal is not None:raise ValueError("configure modal width first")
        return self.core(h,positions,masses,plan,**options)

    def energy_forces(self,z,positions,masses,plan,*,create_graph=False,modal_builder=None,**options):
        if not positions.requires_grad:positions=positions.detach().requires_grad_(True)
        if modal_builder is not None:
            if "modal" in options:raise ValueError("use one modal input")
            options["modal"]=modal_builder(positions)
        out=self(z,positions,masses,plan,**options)
        force=-torch.autograd.grad(out["energy"],positions,create_graph=create_graph)[0]
        return out,force


def spectral_push_forward(features,source,target,maps,target_count,degrees,allowed_changes):
    """Typed spectral transport for caller-supplied intertwiners.
    features[cell,K,fiber,channel], maps[edge,Kout,Kin,outfiber,infiber].
    Degree selection is exact; full SO(3)/SO(d) intertwiner validity must
    be established by the caller. Complex features are supported.
    """
    if features.ndim!=4 or maps.ndim!=5 or maps.shape[0]!=len(source) or len(source)!=len(target):
        raise ValueError("spectral edge/fiber shape mismatch")
    if maps.shape[1:3]!=(len(degrees),len(degrees)) or features.shape[1]!=len(degrees):
        raise ValueError("degree shape mismatch")
    d=torch.as_tensor(degrees,device=maps.device)
    mask=spectral_mask(d,allowed_changes)
    dtype=torch.promote_types(features.dtype,maps.dtype)
    v=torch.einsum("eklai,elih->ekah",(maps*mask[None,:,:,None,None]).to(dtype),features[source].to(dtype))
    return v.new_zeros((target_count,*v.shape[1:])).index_add(0,target,v)


def native_tensor_parameters(report,plan,couplings,quartic,beta,*,max_dofs=512):
    """Bounded bridge to existing nonlinear SU(2) tensor embedding and
    coupled_molecular_forces. K,b describe the SAME ATG sheaf quadratic.
    The native solver jointly reoptimizes electronic tensors and latent x;
    do not add the independently minimized quadratic energy again.
    Caller supplies physical moving-frame one-body coupling templates in
    compatible units. No electronic Hamiltonian replacement.
    """
    m=report["metric"];b=report["source"];w=report["edge_weights"]
    nc,ns,nr=m.shape;d=ns*nr
    if nc*d>max_dofs:raise ValueError("native dense stalk budget exceeded")
    if couplings.ndim!=5 or couplings.shape[:3]!=m.shape or couplings.shape[-1]!=couplings.shape[-2] or quartic.shape!=m.shape or beta.shape!=m.shape:
        raise ValueError("native coupling chart mismatch")
    _,_,_,f,g=plan.indices(m.device)
    D=m.new_zeros((len(f),nc))
    if len(f):
        i=torch.arange(len(f),device=m.device);D[i,g]=1;D[i,f]=-1
    eye=torch.eye(d,dtype=m.dtype,device=m.device)
    K=torch.diag(m.flatten())+torch.einsum("ec,ef,ea,ab->cafb",D,D,w.reshape(len(f),d),eye).reshape(nc*d,nc*d)
    gate=report["cell_weights"][:,None,None]*report["gates"]
    W=couplings*gate[...,None,None]
    return dict(K=K,b=b.flatten(),W=W.reshape(nc*d,*W.shape[-2:]),
                quartic=quartic.flatten(),beta=beta.flatten(),extra_energy=report["extra_energy"])


def solve_atg_tensor_embedding(source,report,plan,couplings,quartic,beta,*,max_dofs=512,**options):
    """Joint stationary native electronic/ATG stalk solve.
    Reference bridge uses the existing native solver's chart limits.
    """
    from .compression.variational_response import nonlinear_tensor_embedding
    p=native_tensor_parameters(report,plan,couplings,quartic,beta,max_dofs=max_dofs)
    extra=p.pop("extra_energy")
    out=nonlinear_tensor_embedding(source,**p,**options)
    return dict(energy=out.energy+extra,result=out)
