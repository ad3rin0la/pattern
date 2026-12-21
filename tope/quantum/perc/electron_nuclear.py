"""Observable-controlled local joint electron/nuclear tensor trains (eV, fs).

Native PERC spin-orbital MPS cores + nuclear modal TT cores, joined by a
separately adaptive bond. Static, finite-dimensional Hermitian product-term
Hamiltonians. Certificates are exact-arithmetic for that Hamiltonian only;
not a bound for nuclear basis, electronic basis, embedding or floating point.
"""
from dataclasses import dataclass
import math
import torch
from .mps_solver import ProductTerm, expectation, two_site_dmrg
from .compression.tensor_train import TensorTrain
from .vibration_response import VibrationResponse

HBAR = 0.6582119569


def scale(x, c):
    return TensorTrain((x.cores[0]*c, *x.cores[1:]))


def inner(x, y):
    e=x.cores[0].new_ones((1,1))
    for a,b in zip(x.cores,y.cores):
        e=torch.einsum('ab,api,bpj->ij',e,a.conj(),b)
    return e.squeeze()


def norm(x):
    # Stable positive norm via QR, including near-cancellation in block sums.
    a=x.cores[0]
    for b in x.cores[1:]:
        _,r=torch.linalg.qr(a.reshape(-1,a.shape[-1]),mode='reduced')
        a=torch.einsum('ab,bpc->apc',r,b)
    return float(torch.linalg.vector_norm(a))


def ranks(x):
    return tuple(a.shape[2] for a in x.cores[:-1])


def round_bonds(x, caps, tolerance):
    """Native TT-SVD convention with independent caps, per-bond discarded norms.

    Orthogonal sweep => total Frobenius error <= sqrt(sum tails**2).
    A cap can override tolerance; report the actual tail, never the requested one.
    """
    if len(caps)!=len(x.cores)-1 or any(c<1 for c in caps) or tolerance<0:
        raise ValueError('invalid bond caps/tolerance')
    a=[c.clone() for c in x.cores]; tails=[0.]*len(caps)
    for i in range(len(a)-1):
        l,d,r=a[i].shape
        q,b=torch.linalg.qr(a[i].reshape(l*d,r),mode='reduced')
        a[i]=q.reshape(l,d,-1)
        a[i+1]=torch.einsum('ab,bpc->apc',b,a[i+1])
    budget=tolerance*tolerance/max(1,len(caps))
    for i in range(len(a)-1,0,-1):
        l,d,r=a[i].shape
        u,s,vh=torch.linalg.svd(a[i].reshape(l,d*r),full_matrices=False)
        k=min(caps[i-1],len(s))
        while k>1 and float(s[k-1:].square().sum())<=budget: k-=1
        tails[i-1]=float(torch.linalg.vector_norm(s[k:]))
        a[i]=vh[:k].reshape(k,d,r)
        a[i-1]=a[i-1]@(u[:,:k]*s[:k])
    return TensorTrain(tuple(a)),math.hypot(*tails),tails


def join(electronic, nuclear_vectors):
    """Join a native electronic MPS (or TensorTrain) and modal product state."""
    e=electronic.cores if isinstance(electronic,TensorTrain) else tuple(electronic)
    if not nuclear_vectors or not e: raise ValueError('both sectors required')
    return TensorTrain(tuple(c.to(torch.complex128) for c in e)+
                       tuple(v.to(torch.complex128).reshape(1,-1,1) for v in nuclear_vectors))


def oscillator(n, quantum, mass=1.):
    """Harmonic oscillator modal basis; q in A, mass in proton masses, quantum=hbar*omega in eV.

    Uses hbar^2/(2*m_p) = 0.002074981 eV A^2. No coordinate grid.
    """
    if n<2 or quantum<=0 or mass<=0: raise ValueError('invalid nuclear mode')
    lowering=torch.diag(torch.arange(1,n,dtype=torch.float64).sqrt(),diagonal=1)
    q=math.sqrt(0.002074981/(mass*quantum))*(lowering+lowering.T)
    h=torch.diag(quantum*(torch.arange(n,dtype=torch.float64)+.5))
    return h,q


@dataclass(frozen=True)
class Observable:
    name: str
    terms: tuple
    tolerance: float
    diameter: float | None = None  # independently valid spectral width, if supplied


class Hamiltonian:
    """Hermitian sum of native ProductTerm objects; no full Kronecker construction.

    Hermiticity is checked structurally (individual Hermitian terms or exact
    conjugate-transpose partners); equivalent but noncanonical sums may be rejected.
    """
    def __init__(self, terms, n_electronic):
        terms=tuple(terms)
        if not terms: raise ValueError('empty Hamiltonian')
        self.shape=tuple(o.shape[0] for o in terms[0].operators)
        self.ne=n_electronic
        if not 1<=self.ne<len(self.shape) or len(self.shape)<2: raise ValueError('invalid partition')
        self.terms=self._convert(terms)
        self._check_hermitian(self.terms)
        self.identity=tuple(torch.eye(d,dtype=torch.complex128) for d in self.shape)
        self.max_exact=tuple(min(math.prod(self.shape[:i]),math.prod(self.shape[i:]))
                             for i in range(1,len(self.shape)))

    def _convert(self, terms):
        out=[]
        for t in terms:
            if len(t.operators)!=len(self.shape): raise ValueError('operator site count')
            ops=tuple(o.detach().to(device='cpu',dtype=torch.complex128) for o in t.operators)
            c=complex(t.coefficient)
            if not math.isfinite(c.real) or not math.isfinite(c.imag): raise ValueError('nonfinite coefficient')
            if any(o.shape!=(d,d) or not torch.isfinite(o).all() for o,d in zip(ops,self.shape)):
                raise ValueError('invalid local operator')
            if c!=0: out.append(ProductTerm(c,ops))
        if not out: # represent zero explicitly
            out=[ProductTerm(0.,tuple(torch.eye(d,dtype=torch.complex128) for d in self.shape))]
        return tuple(out)

    @staticmethod
    def _check_hermitian(terms):
        remaining=list(terms)
        while remaining:
            t=remaining.pop(); c=complex(t.coefficient)
            if c.imag==0 and all(torch.equal(o,o.mH) for o in t.operators): continue
            for j,u in enumerate(remaining):
                if complex(u.coefficient)==c.conjugate() and all(torch.equal(a.mH,b) for a,b in zip(t.operators,u.operators)):
                    remaining.pop(j);break
            else: raise ValueError('terms need explicit adjoint partners')

    @staticmethod
    def operator_bound(terms):
        return sum(abs(t.coefficient)*math.prod(float(torch.linalg.matrix_norm(o,ord=2)) for o in t.operators) for t in terms)

    def observable(self,o):
        t=self._convert(o.terms);self._check_hermitian(t)
        d=2*self.operator_bound(t) if o.diameter is None else float(o.diameter)
        if o.tolerance<=0 or d<0 or not math.isfinite(d): raise ValueError('invalid observable budget')
        return Observable(o.name,t,o.tolerance,d)

    def energy(self,x):
        return float(expectation(x.cores,self.terms).real)

    def values(self,x,observables):
        return {o.name:float(expectation(x.cores,o.terms).real) for o in observables}

    def action(self,x,caps,tolerance,shift=0.,batch=4):
        """H-shift applied termwise; accumulated rounding bound and bond scores.

        Each product term acts exactly on the individual cores. Every addition
        truncation is charged by the triangle inequality. No H^2 or full state.
        """
        terms=self.terms+((ProductTerm(-shift,self.identity),) if shift else ())
        y=None; total=0.; scores=[0.]*len(caps); nround=math.ceil(len(terms)/batch)
        for i,t in enumerate(terms):
            a=TensorTrain(tuple(torch.einsum('pq,aqb->apb',o,c) for o,c in zip(t.operators,x.cores)))
            a=scale(a,t.coefficient)
            y=a if y is None else y.add(a)
            if (i+1)%batch==0 or i+1==len(terms):
                y,e,s=round_bonds(y,caps,tolerance/nround)
                total+=e;scores=[a+b for a,b in zip(scores,s)]
        return y,total,scores


def schmidt_weights(x,bond):
    """Exact finite-TT Schmidt spectrum of a cut, using only QR and local SVD."""
    if not 0<=bond<len(x.cores)-1: raise ValueError('invalid cut')
    a=[c.clone() for c in x.cores]
    for i in range(bond+1):
        l,d,r=a[i].shape;q,b=torch.linalg.qr(a[i].reshape(l*d,r),mode='reduced')
        a[i]=q.reshape(l,d,-1);a[i+1]=torch.einsum('ab,bpc->apc',b,a[i+1])
    for i in range(len(a)-1,bond+1,-1):
        l,d,r=a[i].shape;q,b=torch.linalg.qr(a[i].reshape(l,d*r).mH,mode='reduced')
        a[i]=q.mH.reshape(-1,d,r);a[i-1]=a[i-1]@b.mH
    s=torch.linalg.svdvals(a[bond+1].reshape(a[bond+1].shape[0],-1))
    return s.square()/s.square().sum()


@dataclass(frozen=True)
class Controls:
    state_tolerance: float=1e-3
    energy_tolerance: float=1e-3
    schmidt_tolerance: float=1e-3
    order: int=7
    max_rank: int=24
    min_dt: float=1e-5
    rounding_fraction: float=.05
    max_attempts: int=100


class AdaptiveEN:
    """Residual-certified polynomial propagation in a joint native PERC TT.

    Independently adapts all bonds; no full-space projected eigensolver or grid.
    Fixed Hermitian H and closed evolution only. A common state certificate is
    translated to individual observable budgets via spectral diameters.
    """
    def __init__(self,H,observables=(),controls=Controls()):
        self.H=H; self.obs=tuple(H.observable(o) for o in observables); self.c=controls
        if min(controls.state_tolerance,controls.energy_tolerance,controls.schmidt_tolerance,controls.min_dt)<=0 or controls.order<1 or controls.max_rank<1 or not 0<controls.rounding_fraction<1: raise ValueError('invalid controls')
        self.budget=min(controls.state_tolerance,controls.schmidt_tolerance,
                        *(o.tolerance/o.diameter for o in self.obs if o.diameter>0))
        self.limits=tuple(min(d,controls.max_rank) for d in H.max_exact)

    def _trial(self,x,dt,caps,alloc):
        H=self.H;c=self.c;E=H.energy(x);v=x;p=x
        defects=0.;addition=0.;scores=[0.]*len(caps)
        # A(tau)=sum_j tau^j v_j, tau in [0,1]. The time-integrated defect
        # is bounded by sum_j ||v_j+i dt Hshift v_(j-1)/(hbar*j)||
        # plus dt/(hbar*(k+1))*||Hshift v_k||. Shift is a harmless phase.
        for j in range(1,c.order+1):
            factor=dt/(HBAR*j)
            a,e,s=H.action(v,caps,alloc*c.rounding_fraction/(c.order*max(factor,1e-300)),E)
            v=scale(a,-1j*factor); defects+=factor*e
            scores=[a+factor*b for a,b in zip(scores,s)]
            p,ep,sp=round_bonds(p.add(v),caps,alloc*c.rounding_fraction/c.order)
            addition+=ep;scores=[a+b for a,b in zip(scores,sp)]
        a,e,s=H.action(v,caps,alloc*c.rounding_fraction,E)
        factor=dt/(HBAR*(c.order+1));tail=factor*(norm(a)+e)
        scores=[a+factor*b for a,b in zip(scores,s)]
        n=norm(p)
        if n<1e-15: return None,math.inf,scores,{}
        normalization=abs(n-1.)
        y=scale(p,complex(math.cos(E*dt/HBAR),-math.sin(E*dt/HBAR))/n)
        total=defects+tail+addition+normalization
        return y,total,scores,dict(recurrence_defect=defects,terminal_defect=tail,
                  endpoint_rounding=addition,normalization=normalization)

    def run(self,initial,t_end,dt,callback=None):
        if initial.shape!=self.H.shape or t_end<=0 or dt<=0: raise ValueError('invalid initial state/time')
        x=TensorTrain(tuple(a.to(device='cpu',dtype=torch.complex128) for a in initial.cores))
        n=norm(x)
        if n<1e-15: raise ValueError('zero initial state')
        x=scale(x,1/n);E0=self.H.energy(x);err=0.;t=0.;hist=[]
        if any(a>b for a,b in zip(ranks(x),self.limits)): raise ValueError('initial rank exceeds cap')
        # Try a modest reduction on every bond; recurrence errors charge any omitted directions.
        caps=[max(1,k-1) for k in ranks(x)];h=dt
        while t<t_end-1e-12:
            h=min(h,t_end-t);attempt=0
            while True:
                attempt+=1
                if attempt>self.c.max_attempts: raise RuntimeError('adaptive step attempt limit')
                alloc=max(0.,self.budget-err)*h/(t_end-t)
                y,e,s,info=self._trial(x,h,tuple(caps),alloc)
                ed=abs(self.H.energy(y)-E0) if y is not None else math.inf
                if e<=alloc and ed<=self.c.energy_tolerance: break
                eligible=[i for i in range(len(caps)) if caps[i]<self.limits[i] and s[i]>max(1e-14,alloc*1e-4)]
                if eligible:
                    i=max(eligible,key=lambda j:s[j]);caps[i]=min(self.limits[i],max(caps[i]+1,math.ceil(1.5*caps[i])))
                else:
                    h*=.5
                    if h<self.c.min_dt: raise RuntimeError('certificate/energy unmet at minimum step; increase rank/order or loosen tolerance')
            x=y;t+=h;err+=e
            weights=schmidt_weights(x,self.H.ne-1)
            rec=dict(t=t,dt=h,bound=err,increment=e,attempts=attempt,ranks=ranks(x),caps=tuple(caps),
                     electronic_bonds=ranks(x)[:self.H.ne-1],interface_bond=ranks(x)[self.H.ne-1],
                     nuclear_bonds=ranks(x)[self.H.ne:],parameters=x.parameters,energy_error=ed,
                     schmidt_tail=float(weights[1:].sum()),schmidt_tail_error_bound=min(1.,err),
                     observable_bounds={o.name:o.diameter*min(1.,err) for o in self.obs},
                     observables=self.H.values(x,self.obs),**info)
            hist.append(rec)
            if callback: callback(x,rec)
            caps=[max(1,k-1) for k in ranks(x)]
            h=min(dt,2*h)
        return x,hist


def ground_state(H,occupations,*,rank_schedule=(2,4,8,16),sweeps=8,
                 gap_lower=None,state_tolerance=1e-3,energy_tolerance=1e-4,
                 residual_tolerance=1e-6,local_limit=1024):
    """Native joint two-site DMRG; full local-discrete residual via compressed action.

    No independently proven excited-state lower bound is manufactured. If absent,
    report stationarity only. Native DMRG uses uniform sweep caps; per-bond rank
    adaptivity is implemented for dynamics, not this ground-state initializer.
    """
    out=[]
    for cap in rank_schedule:
        E,cores,_=two_site_dmrg(H.terms,occupations,bond_dim=cap,sweeps=sweeps,local_limit=local_limit)
        x=TensorTrain(tuple(cores));x=scale(x,1/norm(x));E=H.energy(x)
        # Residual calculation can use a larger intermediate cap than the state.
        caps=tuple(min(k,max(2*cap,8)) for k in H.max_exact)
        r,e,_=H.action(x,caps,residual_tolerance/20,E);res=norm(r)+e
        sep=None if gap_lower is None else gap_lower-E
        state_bound=res/sep if sep is not None and sep>0 else None
        energy_bound=res*res/sep if sep is not None and sep>0 else None
        ok=(res<=residual_tolerance and (gap_lower is None or
             (state_bound is not None and state_bound<=state_tolerance and energy_bound<=energy_tolerance)))
        out.append(dict(cap=cap,energy=E,residual_bound=res,state_bound=state_bound,energy_bound=energy_bound,
                        certified_ground=bool(ok and gap_lower is not None),stationary=bool(res<=residual_tolerance),
                        ranks=ranks(x),parameters=x.parameters,accepted=bool(ok)))
        if ok: break
    return x,out

def harmonic_vibration_basis(response: VibrationResponse, cutoffs, *, explicit_electrons):
    """Construct native EN modal operators from a shared equilibrium response.

    Use frozen modes with explicit electronic interactions (no double counting);
    use relaxed modes only for adiabatic nuclear dynamics. The projected
    transition matrix elements are diagnostics, not full electronic operators.
    Coordinates are mass-normalized in proton-mass units.
    """
    quanta, modes = response.modes(frozen=explicit_electrons)
    cutoffs = tuple(cutoffs)
    if len(cutoffs) != len(quanta):
        raise ValueError('one oscillator cutoff per positive mode required')
    operators = tuple(oscillator(n, float(w)) for n,w in zip(cutoffs,quanta))
    return operators, modes, response.modal_couplings(modes)
