"""Shared spatiotemporal density coordinates on a fixed fermionic chart.

Vectorized MPO cores have ket/bra occupation pairs as their physical index.
Only the shared purification is a physical state. Compressed operator fields
are measured approximations and may not themselves be positive.
"""
from dataclasses import dataclass, replace
import math
import torch

from .electron_nuclear import TensorTrain, inner, scale, norm
from .electronic_density import electronic_density
from .mps_solver import ProductTerm, expectation


def _trace(a):
    return a[:, 0, :] + a[:, 3, :]


def restrict(op, start, stop):
    """Partial trace of an interval MPO in fixed orbital order."""
    if not 0 <= start < stop <= len(op.cores):
        raise ValueError("invalid interval")
    left = op.cores[0].new_ones((1,1))
    right = left
    for a in op.cores[:start]:
        left = left @ _trace(a)
    for a in reversed(op.cores[stop:]):
        right = _trace(a) @ right
    cores = list(op.cores[start:stop])
    cores[0] = torch.einsum("ab,bpc->apc", left, cores[0])
    cores[-1] = cores[-1] @ right
    return TensorTrain(tuple(cores))


def purified_density(state, orbital_sites):
    """Normalized electronic MPO, tracing all spectator modes."""
    sites = tuple(orbital_sites)
    if not sites or sites != tuple(sorted(set(sites))) or any(
            i < 0 or i >= len(state.cores) or state.shape[i] != 2 for i in sites):
        raise ValueError("ordered distinct binary orbital sites required")
    weight = inner(state,state).real
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError("invalid purification norm")
    env = state.cores[0].new_ones((1,1))
    cores = []
    active = set(sites)
    for i,a in enumerate(state.cores):
        l,d,r = a.shape
        if i in active:
            b = torch.einsum("api,bqj->abpqij",a,a.conj()).reshape(l*l,4,r*r)
            cores.append(b if env is None else torch.einsum("ab,bpc->apc",env,b))
            env = None
        else:
            b = torch.einsum("api,bpj->abij",a,a.conj()).reshape(l*l,r*r)
            env = b if env is None else env @ b
    if env is not None:
        cores[-1] = cores[-1] @ env
    return scale(TensorTrain(tuple(cores)),1/weight)


def product(a,b):
    return TensorTrain(a.cores+b.cores)


def _match(a,b):
    dtype=torch.promote_types(a.cores[0].dtype,b.cores[0].dtype)
    device=a.cores[0].device
    return (TensorTrain(tuple(c.to(device=device,dtype=dtype) for c in a.cores)),
            TensorTrain(tuple(c.to(device=device,dtype=dtype) for c in b.cores)))


def operator_inner(a,b):
    a,b=_match(a,b)
    return inner(a,b)


def difference(a,b):
    a,b=_match(a,b)
    return a.add(scale(b,-1))


def adjoint(op):
    return TensorTrain(tuple(a[:,[0,2,1,3],:].conj() for a in op.cores))


def charge_commutator(op, charges):
    """Frobenius norm of the additive diagonal charge commutator."""
    result = None
    for i,q in enumerate(charges):
        if q:
            cores = list(op.cores)
            cores[i] = cores[i]*cores[i].new_tensor([0,-q,q,0])[None,:,None]
            term = TensorTrain(tuple(cores))
            result = term if result is None else result.add(term)
    return 0. if result is None else norm(result)


def charge_error(state, sites, charges, target):
    """Normalized norm of (Q-target) applied to the purification.

    A two-channel MPO accumulates the charge sum without a sum of M trains.
    """
    qmap = dict(zip(sites,charges))
    cores = []
    for i,a in enumerate(state.cores):
        zero = torch.zeros_like(a)
        local = zero
        if i in qmap:
            local = a*a.new_tensor([0,qmap[i]])[None,:,None]
        if i == 0:
            local = local-target*a
        top = torch.cat((a,local),2)
        bottom = torch.cat((zero,a),2)
        c = top if i == 0 else torch.cat((top,bottom),0)
        if i == len(state.cores)-1:
            c = c[:,:,a.shape[2]:]
        cores.append(c)
    return norm(TensorTrain(tuple(cores)))/norm(state)


@dataclass(frozen=True)
class Cell:
    start: int
    stop: int
    depth: int
    split: int | None = None

    @property
    def key(self):
        return (self.start,self.stop)


class SpatialHierarchy:
    """Balanced interval tree. Cell ranks are independent and adaptive."""
    def __init__(self,size,splits=None):
        if size < 1:
            raise ValueError("empty orbital chart")
        splits = {} if splits is None else splits
        cells = []
        self.splits = {}
        def visit(a,b,d):
            m=splits.get((a,b),(a+b)//2) if b-a>1 else None
            cells.append(Cell(a,b,d,m))
            if m is not None:
                if not a<m<b:
                    raise ValueError("invalid interval split")
                self.splits[a,b]=m
                visit(a,m,d+1)
                visit(m,b,d+1)
        visit(0,size,0)
        self.cells=tuple(cells)
        self.size=size

    def fields(self,op):
        if op.shape != (4,)*self.size:
            raise ValueError("operator chart mismatch")
        def visit(a,b,rho,d):
            m=self.splits.get((a,b))
            cell=Cell(a,b,d,m)
            if m is None:
                yield cell,rho,rho
                return
            left=restrict(rho,0,m-a)
            right=restrict(rho,m-a,b-a)
            yield cell,rho,difference(rho,product(left,right))
            yield from visit(a,m,left,d+1)
            yield from visit(m,b,right,d+1)
        yield from visit(0,self.size,op,0)

    def objective(self,op,balance=.02):
        return sum((cell.stop-cell.start)*norm(c)+balance*abs(2*cell.split-cell.start-cell.stop)/
                   (cell.stop-cell.start) for cell,_,c in self.fields(op)
                   if cell.split is not None)

    @classmethod
    @torch.no_grad()
    def correlation_tree(cls,op,max_depth,balance=.02):
        """Search contiguous splits by connected operator HS norm.

        The depth limit bounds imbalance. A final whole-tree objective check
        is performed by DensityField before changing the active chart.
        """
        n=len(op.cores)
        splits={}
        def visit(a,b,rho,d):
            if b-a==1:
                return
            remaining=max_depth-d-1
            if remaining<0:
                raise ValueError("tree depth cannot represent all orbitals")
            capacity=2**remaining
            choices=[]
            for m in range(max(a+1,b-capacity),min(b-1,a+capacity)+1):
                l=restrict(rho,0,m-a)
                r=restrict(rho,m-a,b-a)
                c=norm(difference(rho,product(l,r)))
                choices.append(((b-a)*c+balance*abs(2*m-a-b)/(b-a),m,l,r))
            _,m,l,r=min(choices,key=lambda t:(t[0],t[1]))
            splits[a,b]=m
            visit(a,m,l,d+1)
            visit(m,b,r,d+1)
        visit(0,n,op,0)
        return cls(n,splits)



@dataclass(frozen=True)
class ChannelFit:
    coefficients: torch.Tensor
    residual: float
    rank: int
    accepted: bool


class OperatorDNC:
    """Residual-driven DNC operator memory, with no growing state atlas.

    Hermitian operator channels are stored as bounded-bond MPOs. The Gram
    spectrum rejects numerically dependent additions. Symmetry and actual
    residual improvement are audited after compression.
    """
    def __init__(self,max_channels=8,max_bond=32,tolerance=1e-8,
                 symmetry_tolerance=1e-7,conditioning=1e-10):
        if min(max_channels,max_bond)<1 or not all(
            math.isfinite(x) and x>0 for x in (tolerance,symmetry_tolerance,conditioning)
        ) or conditioning>=1:
            raise ValueError("invalid memory controls")
        self.max_channels=max_channels
        self.max_bond=max_bond
        self.tolerance=tolerance
        self.symmetry_tolerance=symmetry_tolerance
        self.conditioning=conditioning
        self.bases={}
        self.version=0

    def _fit(self,value,basis):
        if not basis:
            return value.cores[0].real.new_empty(0),value
        gram=torch.stack([torch.stack([operator_inner(a,b).real.to(value.cores[0].real) for b in basis]) for a in basis])
        rhs=torch.stack([operator_inner(a,value).real.to(value.cores[0].real) for a in basis])
        coefficients=torch.linalg.solve(gram,rhs)
        residual=value
        for c,op in zip(coefficients,basis):
            residual=difference(residual,scale(op,c.to(op.cores[0].device)))
        return coefficients,residual

    @torch.no_grad()
    def discover(self,key,value,charges,max_additions=None):
        basis=self.bases.setdefault(key,[])
        coefficients,residual=self._fit(value,basis)
        error=norm(residual)
        additions=0
        while (error>self.tolerance and len(basis)<self.max_channels and
               (max_additions is None or additions<max_additions)):
            candidate,_=scale(residual,1/error).round(self.max_bond,self.tolerance/(4*error))
            candidate=scale(candidate.add(adjoint(candidate)),.5)
            candidate,_=candidate.round(self.max_bond,0.)
            size=norm(candidate)
            if size<self.conditioning:
                break
            candidate=scale(candidate,1/size)
            if (norm(difference(candidate,adjoint(candidate)))>self.symmetry_tolerance
                or any(charge_commutator(candidate,q)>self.symmetry_tolerance for q in charges)):
                break
            trial=basis+[candidate]
            gram=torch.stack([torch.stack([operator_inner(a,b).real.to(value.cores[0].real) for b in trial]) for a in trial])
            eig=torch.linalg.eigvalsh(gram)
            if eig[0]<=self.conditioning*eig[-1]:
                break
            new_coeff,new_residual=self._fit(value,trial)
            new_error=norm(new_residual)
            if new_error>=error:
                break
            basis.append(candidate)
            self.version+=1
            additions+=1
            coefficients,residual,error=new_coeff,new_residual,new_error
        return ChannelFit(coefficients,error,len(basis),error<=self.tolerance)

    def read(self,key,value):
        """Frozen, differentiable channel coefficients."""
        basis=self.bases.get(key,[])
        c,residual=self._fit(value,basis)
        error=norm(residual)
        return ChannelFit(c,error,len(basis),error<=self.tolerance)

    def reuse(self,key,value,prediction):
        """Accept a temporal coefficient forecast only with a fresh HS residual.

        Avoid forming the Gram system for an accurate prediction.
        Forecasts are detached; use read() for differentiable evaluation.
        """
        basis=self.bases.get(key,[])
        if not basis or len(prediction)!=len(basis):
            return None
        prediction=prediction.to(value.cores[0].real)
        error=norm(difference(value,self.reconstruct(key,prediction)))
        if error<=self.tolerance:
            return ChannelFit(prediction,error,len(basis),True)
        return None

    def reconstruct(self,key,coefficients):
        basis=self.bases[key]
        if len(coefficients)!=len(basis) or not basis:
            raise ValueError("coefficient/basis mismatch")
        result=scale(basis[0],coefficients[0].to(basis[0].cores[0].device))
        for c,op in zip(coefficients[1:],basis[1:]):
            result=difference(result,scale(op,-c.to(op.cores[0].device)))
        return result


class JointTemporalModes:
    """Bounded coefficient-window SVD across all cell and cumulant channels.

    Reset when the dictionary changes so temporal modes cannot silently use
    inconsistent coordinates. Linear extrapolation is advisory.
    """
    def __init__(self,window=8,max_rank=4,tolerance=1e-7):
        if min(window,max_rank)<1 or not math.isfinite(tolerance) or tolerance<0:
            raise ValueError("invalid temporal controls")
        self.window,self.max_rank,self.tolerance=window,max_rank,tolerance
        self.version=None
        self.rows,self.times=[],[]
        self.modes=self.amplitudes=None
        self.error=math.inf

    @torch.no_grad()
    def append(self,time,row,version):
        if not math.isfinite(time) or not torch.isfinite(row).all() or row.ndim!=1:
            raise ValueError("invalid temporal sample")
        if self.times and time<=self.times[-1]:
            raise ValueError("time must increase")
        if self.version!=version:
            self.rows,self.times=[],[]
            self.version=version
        if self.rows and self.rows[-1].shape!=row.shape:
            raise ValueError("coordinate chart mismatch")
        self.rows=(self.rows+[row.detach().clone()])[-self.window:]
        self.times=(self.times+[float(time)])[-self.window:]
        u,s,vh=torch.linalg.svd(torch.stack(self.rows),full_matrices=False)
        rank=min(self.max_rank,len(s))
        while rank>0 and float(torch.linalg.vector_norm(s[rank-1:]))<=self.tolerance:
            rank-=1
        self.error=float(torch.linalg.vector_norm(s[rank:]))
        self.modes=vh[:rank]
        self.amplitudes=u[:,:rank]*s[:rank]
        return self.error

    def predict(self,time):
        if not self.times or time<self.times[-1] or not math.isfinite(time):
            raise ValueError("prediction requires a future time")
        a=self.amplitudes[-1]
        if len(self.times)>1:
            a=a+(time-self.times[-1])/(self.times[-1]-self.times[-2])*(a-self.amplitudes[-2])
        return a@self.modes


@dataclass(frozen=True)
class FieldSample:
    density: object
    cells: tuple
    fits: tuple
    coordinates: torch.Tensor
    version: int
    temporal_error: float | None
    prediction_error: float | None
    root_error_bound: float
    reused_cells: int
    topology_changed: bool = False
    refinement_count: int = 0
    transport_error: float = 0.
    orbital_subspace_error: float = 0.
    orbital_order: tuple = ()
    permutation_error: float = 0.

    @property
    def accepted(self):
        return all(f.accepted for f in self.fits)


class DensityField:
    """One shared purification, four coupled field hierarchies.

    Charge labels are total N and optional twice-Sz. Between evaluations,
    orbital links and audited adaptive intervals may update the chart.
    The current basis must be held fixed across a force evaluation. Higher spatial connected operators
    carry arbitrary many-body coherence; explicit fermion probes are k=1,2.
    """
    def __init__(self,orbital_sites,electrons,*,spin=None,spin_target=None,
                 probes=(),memory=None,temporal=None,sector_tolerance=1e-7,
                 adaptive_topology=False, max_depth=None, controller=None,
                 refinement_budget=None, topology_hysteresis=1e-6,
                 adaptive_order=False, permutation_bond=128, permutation_tolerance=1e-10):
        self.sites=tuple(orbital_sites)
        self.hierarchy=SpatialHierarchy(len(self.sites))
        self.adaptive_topology=adaptive_topology
        self.adaptive_order=adaptive_order
        self.orbital_order=tuple(range(len(self.sites)))
        self.permutation_bond=permutation_bond
        self.permutation_tolerance=permutation_tolerance
        initial_depth=max(c.depth for c in self.hierarchy.cells)
        self.max_depth=(initial_depth+int(bool(adaptive_topology))) if max_depth is None else max_depth
        if not isinstance(self.max_depth,int) or self.max_depth<initial_depth:
            raise ValueError("invalid maximum tree depth")
        self.modal_depth=self.max_depth+1
        self.controller=controller
        if refinement_budget is not None and (not isinstance(refinement_budget,int) or refinement_budget<0):
            raise ValueError("invalid refinement budget")
        self.refinement_budget=refinement_budget
        if not math.isfinite(topology_hysteresis) or topology_hysteresis<0:
            raise ValueError("invalid topology hysteresis")
        self.topology_hysteresis=topology_hysteresis
        if not isinstance(electrons,int) or not 0<=electrons<=len(self.sites):
            raise ValueError("invalid electron sector")
        if (self.sites!=tuple(sorted(set(self.sites))) or
            not math.isfinite(sector_tolerance) or sector_tolerance<=0):
            raise ValueError("invalid chart or tolerance")
        self.charges=[(1,)*len(self.sites)]
        self.targets=[electrons]
        if spin is not None:
            if len(spin)!=len(self.sites) or any(q not in (-1,1) for q in spin) or not isinstance(spin_target,int):
                raise ValueError("spin labels and twice-Sz target required")
            self.charges.append(tuple(spin))
            self.targets.append(spin_target)
        self.probes=tuple(tuple(p) for p in probes)
        self.memory=memory if memory is not None else OperatorDNC()
        self.temporal=temporal if temporal is not None else JointTemporalModes()
        self.sector_tolerance=sector_tolerance

    def sample_su2(self,model,**options):
        from .density_su2 import sample_su2
        return sample_su2(self,model,**options)

    def sample_in_frame(self,state,link,*,refine=False,time=None,orbital_order=None,**transport_options):
        """Pull a current-frame purification back to the dictionary frame."""
        from .density_transport import transport_orbitals
        result=transport_orbitals(state,self.sites,link,**transport_options)
        sample=self.sample(result.state,refine=refine,time=time,orbital_order=orbital_order)
        return replace(sample,transport_error=result.error_bound,
                       orbital_subspace_error=result.subspace_error),result

    @torch.no_grad()
    def _adapt(self,rho):
        candidate=SpatialHierarchy.correlation_tree(rho,self.max_depth)
        if candidate.splits==self.hierarchy.splits:
            return False
        if candidate.objective(rho)+self.topology_hysteresis>=self.hierarchy.objective(rho):
            return False
        # Reuse unchanged interval/split channels, evict obsolete ones.
        old={c.key:c.split for c in self.hierarchy.cells}
        new={c.key:c.split for c in candidate.cells}
        self.memory.bases={k:v for k,v in self.memory.bases.items()
                           if k in new and old.get(k)==new[k]}
        self.memory.version+=1
        self.hierarchy=candidate
        return True

    def sample(self,state,*,refine=False,time=None,orbital_order=None):
        if time is not None and (not math.isfinite(time) or
                (self.temporal.times and time<=self.temporal.times[-1])):
            raise ValueError("time must increase")
        from .orbital_ordering import permute_orbitals, correlation_order, ordering_cost
        for q,target in zip(self.charges,self.targets):
            if charge_error(state,self.sites,q,target)>self.sector_tolerance:
                raise ValueError("purification outside required charge sector")
        density=electronic_density(state,self.sites,probes=self.probes)
        order=self.orbital_order
        if orbital_order is not None:
            if not refine:
                raise ValueError("reordering is a discrete refinement")
            order=tuple(orbital_order)
        elif refine and self.adaptive_order:
            affinity=density.gamma.detach().abs().square()
            proposal=correlation_order(affinity,order)
            if ordering_cost(affinity,proposal)+self.topology_hysteresis<ordering_cost(affinity,order):
                order=proposal
        changed=order!=self.orbital_order
        if order!=tuple(range(len(self.sites))):
            result=permute_orbitals(state,self.sites,order,max_bond=self.permutation_bond,
                                    tolerance=self.permutation_tolerance,
                                    differentiable=not refine and any(c.requires_grad for c in state.cores))
            spatial_state=result.state
            permutation_error=result.error_bound
        else:
            spatial_state=state
            permutation_error=0.
        if changed:
            # Cell identities include their orbital labels. Invalidate old
            # dictionaries rather than silently mixing distinct fermionic charts.
            self.memory.bases.clear()
            self.memory.version+=1
            self.orbital_order=order
            self.hierarchy=SpatialHierarchy(len(self.sites))
        rho=purified_density(spatial_state,self.sites)
        topology_changed=self._adapt(rho) if refine and self.adaptive_topology else False
        topology_changed=topology_changed or changed
        cells,fits,rows=[],[],[]
        reused_cells=0
        forecast=None
        if (refine and time is not None and self.temporal.times and
                self.temporal.version==self.memory.version):
            forecast=self.temporal.predict(time)
        values=list(self.hierarchy.fields(rho))
        pending=[]
        for cell,_,connected in values:
            fit=None
            if forecast is not None and self.temporal.version==self.memory.version:
                start=len(cells)*self.memory.max_channels
                rank=len(self.memory.bases.get(cell.key,[]))
                fit=self.memory.reuse(cell.key,connected,forecast[start:start+rank])
                reused_cells+=int(fit is not None)
            if fit is None:
                fit=self.memory.read(cell.key,connected)
            cells.append(cell)
            fits.append(fit)
            if refine and not fit.accepted and fit.rank<self.memory.max_channels:
                score=(fit.residual if self.controller is None else
                       self.controller.score(cell,fit,self.memory.max_channels))
                pending.append((score,len(cells)-1))
        # The derivative of the global recursive bound gives each local
        # residual's current influence. Update it after every accepted action.
        def sensitivities():
            bounds={}
            for cell,fit in reversed(list(zip(cells,fits))):
                error=fit.residual
                if cell.split is not None:
                    l,r=bounds[cell.start,cell.split],bounds[cell.split,cell.stop]
                    error+=l+r+l*r
                bounds[cell.key]=error
            weights={(0,len(self.sites)):1.}
            for cell in cells:
                if cell.split is not None:
                    l,r=(cell.start,cell.split),(cell.split,cell.stop)
                    w=weights[cell.key]
                    weights[l]=w*(1+bounds[r])
                    weights[r]=w*(1+bounds[l])
            return weights
        remaining=self.refinement_budget
        refinement_count=0
        while pending and remaining!=0:
            if self.controller is not None and hasattr(self.controller,"score_bound"):
                weights=sensitivities()
                pending=[(self.controller.score_bound(cells[i],fits[i],self.memory.max_channels,
                         weights[cells[i].key]),i) for _,i in pending]
            pending.sort(key=lambda x:(-x[0],x[1]))
            _,i=pending.pop(0)
            cell,_,connected=values[i]
            before=fits[i]
            charges=[tuple(q[j] for j in order[cell.start:cell.stop]) for q in self.charges]
            after=self.memory.discover(cell.key,connected,charges,max_additions=remaining)
            added=after.rank-before.rank
            if remaining is not None:
                remaining-=added
            refinement_count+=added
            fits[i]=after
            if self.controller is not None:
                new_ops=self.memory.bases[cell.key][before.rank:]
                cost=1+sum(op.parameters for op in new_ops)
                self.controller.observe(cell,before,after,self.memory.max_channels,cost)
        rows=[torch.nn.functional.pad(f.coefficients,(0,self.memory.max_channels-f.rank))
              for f in fits]
        coordinates=torch.cat((*rows,density.probe_values()))
        prediction_error=temporal_error=None
        if time is not None:
            if self.temporal.version==self.memory.version and self.temporal.times:
                prediction_error=float(torch.linalg.vector_norm(coordinates.detach()-self.temporal.predict(time)))
            temporal_error=self.temporal.append(time,coordinates,self.memory.version)
        # Exact normalized marginals have HS norms <= 1. Inductively bound
        # child-product error by a+b+a*b, adding the connected residual.
        bounds={}
        for cell,fit in reversed(list(zip(cells,fits))):
            error=fit.residual
            if cell.stop-cell.start>1:
                m=cell.split
                a,b=bounds[(cell.start,m)],bounds[(m,cell.stop)]
                error+=a+b+a*b
            bounds[cell.key]=error
        return FieldSample(density,tuple(cells),tuple(fits),coordinates,self.memory.version,
                           temporal_error,prediction_error,bounds[(0,len(self.sites))],reused_cells,topology_changed,refinement_count,
                           orbital_order=order,permutation_error=permutation_error)


def variational_energy(state,terms,nuclear_energy=0.):
    """Differentiable normalized physical energy using live product terms.

    Hermitian Hamiltonian required. Do not pass terms converted by EN's
    static Hamiltonian class, which detaches geometry-dependent integrals.
    """
    terms=tuple(terms)
    if not terms or any(len(t.operators)!=len(state.cores) or
        any(o.shape!=(d,d) for o,d in zip(t.operators,state.shape)) for t in terms):
        raise ValueError("invalid Hamiltonian terms")
    dtype=state.cores[0].dtype
    device=state.cores[0].device
    for t in terms:
        if isinstance(t.coefficient,torch.Tensor):
            dtype=torch.promote_types(dtype,t.coefficient.dtype)
        elif isinstance(t.coefficient,complex) and not dtype.is_complex:
            dtype=torch.complex128 if dtype==torch.float64 else torch.complex64
        for o in t.operators:
            dtype=torch.promote_types(dtype,o.dtype)
    terms=[ProductTerm(torch.as_tensor(t.coefficient,device=device,dtype=dtype),
           tuple(o.to(device=device,dtype=dtype) for o in t.operators)) for t in terms]
    state=TensorTrain(tuple(a.to(dtype) for a in state.cores))
    weight=inner(state,state).real
    if not torch.isfinite(weight) or weight<=0:
        raise ValueError("invalid variational norm")
    energy=expectation(state.cores,terms)/weight
    if energy.is_complex() and abs(float(energy.imag))>1e-7:
        raise ValueError("nonreal energy")
    return energy.real+nuclear_energy


def conservative_force(positions,state_builder,hamiltonian_builder,nuclear_energy):
    """Total energy gradient for a differentiable electronic state chart."""
    energy=variational_energy(state_builder(positions),hamiltonian_builder(positions),
                              nuclear_energy(positions))
    force,=torch.autograd.grad(energy,positions,create_graph=True)
    return energy,-force
