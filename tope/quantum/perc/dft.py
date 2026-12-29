"""Native restricted Kohn–Sham LDA on explicit numerical quadrature.

Atomic units, unpolarized Dirac exchange and optional PZ81 correlation.
No DFT nuclear gradients, GGA, hybrid functionals, or adaptive grids.
"""
import math
import torch
from .electronic import SCFResult
from .compression.cholesky import coulomb
from .integrals import molecular_integrals


def ao_values(aos, positions, points):
    r=torch.as_tensor(positions,dtype=torch.float64,device=points.device)
    values=[]
    for ao in aos:
        d=points-r[ao.atom]
        angular=(d**d.new_tensor(ao.angular)).prod(-1)
        radial=sum(w*torch.exp(-a*d.square().sum(-1)) for a,w in zip(ao.exponents,ao.weights))
        values.append(angular*radial)
    return torch.stack(values,dim=1)


def box_grid(positions,spacing=.35,padding=7.,max_points=500000):
    """Simple uniform midpoint grid; convergence must be checked by refinement."""
    r=torch.as_tensor(positions,dtype=torch.float64)
    if spacing<=0 or padding<=0: raise ValueError("invalid grid controls")
    lo=r.min(0).values-padding; hi=r.max(0).values+padding
    n=torch.ceil((hi-lo)/spacing).long()
    if n.prod()>max_points: raise ValueError("grid point cap exceeded")
    delta=(hi-lo)/n
    axes=[lo[k]+(torch.arange(n[k],dtype=r.dtype,device=r.device)+.5)*delta[k] for k in range(3)]
    points=torch.cartesian_prod(*axes)
    return points,torch.ones(len(points),dtype=r.dtype,device=r.device)*delta.prod()


def lda_xc(rho, correlation=True):
    """Return energy density per volume and derivative wrt total density."""
    if torch.any(rho < -1e-10): raise ValueError("negative electron density")
    x=rho.clamp_min(1e-30)
    cx=.75*(3/math.pi)**(1/3)
    ex=-cx*x**(1/3)
    vx=4/3*ex
    if not correlation: return rho*ex,vx
    rs=(3/(4*math.pi*x))**(1/3)
    a,b,c,d=.0311,-.048,.0020,-.0116
    small=a*rs.log()+b+c*rs*rs.log()+d*rs
    ds=a/rs+c*(rs.log()+1)+d
    gamma,b1,b2=-.1423,1.0529,.3334
    denom=1+b1*rs.sqrt()+b2*rs
    large=gamma/denom
    dl=-gamma*(b1/(2*rs.sqrt())+b2)/denom.square()
    ec=torch.where(rs<1,small,large)
    dec=torch.where(rs<1,ds,dl)
    return rho*(ex+ec),vx+ec-rs*dec/3


class RecursiveXC:
    """Pairwise integration on a fixed AO grid, scoped to one SCF solve.

    Reuse exact density matches only. Differentiable evaluations always
    rebuild all leaves so equal values never substitute stale derivatives.
    Cache storage scales as the number of grid points plus one AO matrix
    per leaf. This does not estimate spatial quadrature error.
    """

    def __init__(self, ao, weights, block_size, correlation=True):
        if type(block_size) is not int or block_size < 1 or not len(ao):
            raise ValueError("need a positive block size and nonempty grid")
        if ao.ndim != 2 or weights.shape != (len(ao),):
            raise ValueError("incompatible AO grid and weights")
        self._ao = ao.clone()
        self._weights = weights.clone()
        self._size = block_size
        self._correlation = correlation
        self._cache = {}
        self.reused_points = 0

    def __call__(self, p):
        ao, weights = self._ao, self._weights
        cacheable = not any(x.requires_grad for x in (ao, weights, p))
        self.reused_points = 0

        def integrate(lo, hi):
            if hi - lo > self._size:
                mid = (lo + hi) // 2
                el, vl = integrate(lo, mid)
                er, vr = integrate(mid, hi)
                return el + er, vl + vr

            a, w = ao[lo:hi], weights[lo:hi]
            rho = (a @ p * a).sum(dim=1)
            previous = self._cache.get(lo)
            if cacheable and previous is not None and torch.equal(previous[0], rho):
                self.reused_points += hi - lo
                return previous[1], previous[2]
            exc, v = lda_xc(rho, self._correlation)
            energy = w @ exc
            potential = a.T @ ((w * v)[:, None] * a)
            if cacheable:
                self._cache[lo] = (rho, energy, potential)
            return energy, potential

        energy, potential = integrate(0, len(ao))
        return energy.clone(), potential.clone()


def rks(h,eri,overlap,electrons,ao,weights,*,constant=0.,correlation=True,
        damping=.5,tolerance=1e-8,max_iter=200,xc_block_size=None):
    """Set xc_block_size to opt into recursive fixed-grid XC integration."""
    n=len(h)
    if not 0<electrons<=2*n or electrons%2 or ao.ndim!=2 or ao.shape[1]!=n or weights.shape!=(len(ao),):
        raise ValueError("invalid restricted KS inputs")
    if torch.any(weights<=0) or not 0<=damping<1 or tolerance<=0 or max_iter<1:
        raise ValueError("invalid quadrature or SCF controls")
    s,u=torch.linalg.eigh(overlap)
    if torch.any(s<=1e-10): raise ValueError("singular overlap")
    x=(u*s.rsqrt())@u.T
    def diagonalize(f):
        eps,c=torch.linalg.eigh(x.T@f@x);c=x@c
        occ=c[:,:electrons//2]
        return eps,c,2*occ@occ.T
    recursive = None if xc_block_size is None else RecursiveXC(
        ao, weights, xc_block_size, correlation)
    def evaluate(p):
        j=coulomb(eri,p)
        if recursive is None:
            rho=torch.einsum("gp,pq,gq->g",ao,p,ao)
            exc,v=lda_xc(rho,correlation)
            vxc=ao.T@((weights*v)[:,None]*ao)
            xc_energy=(weights*exc).sum()
        else:
            xc_energy,vxc=recursive(p)
        energy=torch.as_tensor(constant,dtype=h.dtype,device=h.device)+(p*h).sum()+.5*(p*j).sum()+xc_energy
        return h+j+vxc,energy
    p=diagonalize(h)[2]
    for i in range(1,max_iter+1):
        f,_=evaluate(p);eps,c,new=diagonalize(f)
        residual=torch.linalg.norm(x.T@(f@p@overlap-overlap@p@f)@x)
        if torch.linalg.norm(new-p)<tolerance and residual<tolerance:
            return SCFResult(evaluate(new)[1],new,c,eps,residual,i)
        p=damping*p+(1-damping)*new
    raise RuntimeError("native RKS failed to converge")


def molecular_rks(atomic_numbers,positions,*,points=None,weights=None,
                  spacing=.35,padding=7.,scf_options=None,**integral_options):
    ints=molecular_integrals(atomic_numbers,positions,**integral_options)
    if (points is None)!=(weights is None): raise ValueError("provide both grid points and weights")
    if points is None: points,weights=box_grid(positions,spacing,padding)
    points=torch.as_tensor(points,dtype=torch.float64);weights=torch.as_tensor(weights,dtype=torch.float64)
    return rks(ints.core,ints.eri,ints.overlap,ints.electrons,
               ao_values(ints.aos,positions,points),weights,constant=ints.constant,
               **(scf_options or {}))
