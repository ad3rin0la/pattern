"""Reference kernels; not yet production electronic or nuclear dynamics."""
import math
import itertools
import torch
from .hyperspherical import harmonic_dimension,harmonic_labels,evaluate,casimir,leaves


def rotation_generators(tree,k,*,max_modes=64,tol=1e-8):
    """Real skew generators G_ab of x_a d_b - x_b d_a in degree k.
    Uses the same bounded polynomial collocation as recoupling. Audit
    skew symmetry and quadratic Casimir. Hermitian L_ab = -i G_ab.
    """
    d=len(leaves(tree));g=harmonic_dimension(d,k)
    if g<1 or g>max_modes or sorted(leaves(tree))!=list(range(d)):
        raise ValueError("generator mode budget or coordinate tree")
    rng=torch.Generator().manual_seed(63)
    x=torch.randn(max(64,4*g),d,dtype=torch.double,generator=rng)
    x=(x/x.norm(dim=-1,keepdim=True)).requires_grad_()
    labels=tuple(harmonic_labels(tree,k))
    A=evaluate(x,tree,labels)
    grad=torch.stack([torch.autograd.grad(A[:,i].sum(),x,retain_graph=True)[0]
                      for i in range(g)],dim=1)
    A=A.detach();x=x.detach()
    G={}
    for a in range(d):
        for b in range(a+1,d):
            rhs=x[:,a,None]*grad[:,:,b]-x[:,b,None]*grad[:,:,a]
            mat=torch.linalg.lstsq(A,rhs,driver="gelsd").solution
            if (mat+mat.mT).norm()>tol:
                raise RuntimeError("skew generator audit failed")
            G[a,b]=mat
    C=-sum((v@v for v in G.values()),A.new_zeros((g,g)))
    if (C-casimir(d,k)*torch.eye(g,dtype=A.dtype)).norm()>tol:
        raise RuntimeError("Casimir audit failed")
    return G


def antisymmetrize(fn,electrons,spins,*,max_electrons=6):
    """Explicit small-system antisymmetrizer, simultaneous space/spin.
    fn must be an amplitude, not an energy or density. 1/N! projector.
    The native orbital SU(2) solver already enforces fermionic algebra.
    """
    n=len(electrons)
    if n<1 or n>max_electrons or len(spins)!=n:
        raise ValueError("antisymmetrizer budget or spin mismatch")
    out=None
    for p in itertools.permutations(range(n)):
        sign=(-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        v=sign*fn(electrons[list(p)],spins[list(p)])
        out=v if out is None else out+v
    return out/math.factorial(n)


def complement_basis(orbital,extra,*,tol=1e-10):
    """Orthonormal complement in common quadrature/orthonormal metric.
    Columns of orbital must be orthonormal, extra is already fermionic.
    Returns an audited numerical span, not molecular integral generation.
    Hard rank changes are for fixed chart planning, not differentiation.
    """
    if orbital.ndim!=2 or extra.ndim!=2 or orbital.shape[0]!=extra.shape[0]:
        raise ValueError("basis shape mismatch")
    I=torch.eye(orbital.shape[1],dtype=orbital.dtype,device=orbital.device)
    if not torch.allclose(orbital.mH@orbital,I,atol=tol,rtol=0):
        raise ValueError("orbital basis must be orthonormal")
    B=extra-orbital@(orbital.mH@extra)
    U,s,_=torch.linalg.svd(B,full_matrices=False)
    keep=s>tol
    return U[:,keep],s


def feshbach(Hpp,Hpq,Hqq,energy,*,gap_tol=1e-8):
    """Energy-dependent complement correction; caller supplies physical
    Hermitian blocks. Reject unresolved resonant complementary states.
    """
    I=torch.eye(Hqq.shape[0],dtype=Hqq.dtype,device=Hqq.device)
    M=energy*I-Hqq
    if torch.linalg.svdvals(M).min()<gap_tol:
        raise RuntimeError("near-resonant complement; retain states explicitly")
    return Hpp+Hpq@torch.linalg.solve(M,Hpq.mH)


def radial_hamiltonian(grid,angular,mass=1.):
    """Bounded coupled radial finite-difference reference (atomic units).
    Uniform positive interior grid, zero Dirichlet endpoint ghosts.
    angular[r] includes centrifugal correction and all channel couplings.
    Dense reference only: no scattering boundary conditions or MD claim.
    """
    if grid.ndim!=1 or len(grid)<2 or mass<=0 or (grid<=0).any():
        raise ValueError("invalid radial grid")
    h=grid[1]-grid[0]
    if h<=0 or not torch.allclose(grid[1:]-grid[:-1],h.expand(len(grid)-1)):
        raise ValueError("uniform increasing grid required")
    if angular.ndim!=3 or angular.shape[0]!=len(grid) or angular.shape[1]!=angular.shape[2] or not torch.allclose(angular,angular.mH):
        raise ValueError("Hermitian angular channels required")
    n,c=len(grid),angular.shape[1]
    if n*c>2048:
        raise ValueError("dense radial reference budget exceeded")
    eye=torch.eye(n,dtype=angular.dtype,device=angular.device)
    e=torch.ones(n-1,dtype=angular.dtype,device=angular.device)
    T=(2*eye-torch.diag(e,1)-torch.diag(e,-1))/(2*mass*h.square())
    return torch.kron(T,torch.eye(c,dtype=angular.dtype,device=angular.device))+torch.block_diag(*angular.unbind())


def channel_connection(left,right,step,*,min_overlap=1e-6):
    """Finite-step subspace transport, link matrix from polar overlap.
    Link approximates parallel transport; not a complete derivative
    coupling for truncated angular channels.
    """
    if step<=0 or left.shape!=right.shape or left.ndim!=2:
        raise ValueError("invalid channel frames")
    U,s,Vh=torch.linalg.svd(left.mH@right)
    if s.min()<min_overlap:
        raise RuntimeError("channel overlap lost; refine step/subspace")
    return U@Vh,s
