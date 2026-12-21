# PERC conservative spatiotemporal tensor computer

## Contract and scope

This reference implementation unifies oriented incidence, a shared adaptive
coefficient basis, conservation by potential representation, cochain-compatible
spacetime mesh transfers, matrix-free screened Hodge response, and a balanced
Schur elimination on fixed-width strips. It is an independent research layer in
`tope.quantum.perc.stokes`, not a replacement for electronic Hamiltonians,
QM/MM force calculations, or the trained CCANN/DNC. The reference backend is
NumPy/SciPy on CPU.

### 1. Exact structural theorem

Let C^k be finite oriented cochains with coboundary D_k and D_(k+1) D_k=0.
A common coefficient space V is used at every degree. On a product complex
the differential is D_x tensor I + (-1)^k I tensor D_t on spatial degree k.
Cross terms cancel with opposite signs, so the square is zero.

For a common orthonormal coefficient basis U and protected vectors L with
range(L) contained in range(U), restriction is I tensor U* and prolongation
is I tensor U. They commute with every differential D_k tensor I. For
every field v, L* U U* v = L* v. Thus protected linear observables and
nilpotency survive rank changes. Arbitrary degree-dependent SVD does not
satisfy this condition.

A source-constrained cochain j with D j = s is represented as
j = j_part + D a + h, with D j_part = s and D h = 0. Store the particular
solution and necessary harmonic channel without truncation. Replacing a by
any compressed a_r leaves D j = s. On a spacetime rectangle, j = -rho dx +
J dt gives D j = integrated continuity source. Each oriented interface
occurs twice with opposite signs on adjacent top cells. Summing their
equations cancels internal fluxes and gives the conservation law on the parent
chain. The prototype constructs the curl part and accepts a supplied
particular/harmonic part; it does not solve for an arbitrary prescribed source.

On a coarsened interval, P0 selects knots and P1 sums edges between knots.
I0 linearly interpolates and I1 distributes each coarse edge integral evenly
among its fine edges. Then P1 D = D_c P0, D I0 = I1 D_c, and P I = identity,
by telescoping. Tensor products of these transfers are commuting on the
spacetime product, and their compositions remain commuting at any hierarchy
depth. Adaptive knot selection separately bounds max vertex interpolation
errors on each axis by epsilon/2; convex interpolation cannot amplify the
other axis's max error, hence the product error is at most epsilon on degree
0. This is not a uniform bound for arbitrary metrics or other degrees.

### 2. Constructive uniform Green theorem

Consider A = mu I + D_(k-1) D_(k-1)* + D_k* D_k, with Euclidean inner
product. Assume mu >= a > 0 and incidence matrices with uniformly bounded
absolute row and column sums. (The prototype uses a fixed positive shift.)
Then a I <= A <= b I for a size-independent b from the induced matrix norm
bound ||D||_2^2 <= ||D||_1 ||D||_infinity.

Let omega = 2/(a+b), rho = (b-a)/(b+a) < 1. The polynomial
G_m = omega sum_{j=0}^{m-1}(I-omega A)^j
satisfies A^-1-G_m = (I-omega A)^m A^-1, so
||A^-1-G_m||_2 <= rho^m/a. Choose m=O(log(1/epsilon)), uniformly over
space/time extent. For any RHS, the computed solution's residual supplies
||u-u_hat|| <= ||f-A u_hat||/a. This representation is an operator circuit,
not a low-rank approximation to the complete inverse matrix.

The same proof extends to an unshifted Hodge pseudoinverse on the harmonic
complement only if the positive spectrum has a uniform lower and upper bound
(in the chosen metric), and the harmonic projector is carried exactly.
Growing unshifted grids generally lack this lower bound. Screening modifies
the operator; it must be physically justified, not used to claim accuracy for
an unscreened electronic Hamiltonian.

### 3. Uniform adaptive channel theorem (conditional)

For a family of sources expressed in a common orthogonal protected/adaptive
basis, suppose the adaptive covariance singular-value tail is bounded by
A0 exp(-alpha r), relative to squared physical source norm. Choose the
protected q-dimensional span plus r adaptive directions. Then relative
source projection error is at most sqrt(A0) exp(-alpha r/2), and
r = O(log(1/epsilon)) for uniform constants. If the actual weighted tail
is polynomial, use its measured rank instead. SharedChannels.fit discovers
the best residual subspace from supplied dense calibration snapshots with a
single SVD. It certifies the calibration aggregate; new sources are checked
separately. It is not a matrix-free many-electron discovery algorithm.

For A acting as A_spatial tensor I on coefficient space,
the Green polynomial commutes with U. With encoded source F_r and residual
R_r = F_r - A U_hat_r, the decoded error is bounded by
(||F - F_r U^T|| + ||R_r||)/a (row coefficient notation, complex conjugation
in encoding). This follows by triangle inequality and the inverse bound;
certification is on the full supplied source, not inferred from conservation.
The prototype uses Euclidean/Frobenius norms. A general molecular Hamiltonian
mixes electron channels, so this commuting tensor-product assumption
requires independent verification or an explicit operator projection defect
bound.

For N bounded-incidence spacetime cells and c=q+r retained coefficients,
each polynomial iteration costs O(Nc), with O(Nc) workspace, so the
operator apply costs O(Nc log(1/epsilon)); with exponential channel tails
this is O(N log^2(1/epsilon)). The ideal synchronous depth is
O(log(1/epsilon)) local stencil rounds, plus reductions and transfers;
balanced aggregation has O(log N) levels. This accounts for applying an
already available basis to encoded data, not full-snapshot SVD or
materialization of dense decoded outputs. Local error assembly in the stated
norm follows from the global spectral lower bound. No uniform estimate for
extensive total-energy error or realistic molecular RDM error is claimed.

### 4. Exact hierarchical Green result for bounded-width separators

For a positive definite operator split into left/right blocks, off-diagonal
inverse block is -A_LL^-1 A_LR S_R^-1. Its rank is at most rank(A_LR),
bounded by the interface dimension when the coupling is supported on a
separator. This proves exact uniform off-diagonal Green rank on the
degree-0 spacetime strip with fixed spatial width w: splitting at a time
interface gives rank <= w, or <= w c in the retained multi-channel system.
This is not a rank bound across arbitrarily wide spacetime separators.

strip_green implements batched odd/even Schur elimination and downward
reconstruction, with O(log T) elimination levels and
O(T w^3 + T w^2 c) arithmetic, O(T(w^2 + wc)) storage.
For fixed w, all odd slabs at a level can execute independently. This is a
genuinely hierarchical direct solve, not a dense inverse, though local
NumPy execution is not a tested distributed/GPU scheduler.

## Usage

```python
import numpy as np
from tope.quantum.perc.stokes import (
    SpaceTimeComplex, SharedChannels, ConservativeTensorComputer
)

mesh = SpaceTimeComplex(65, 33)
# Vertex fields in coefficient space (example only).
f = np.random.default_rng(22).normal(size=(mesh.sizes[0], 32))
f *= np.exp(-np.arange(32))
basis = SharedChannels.fit([f], np.eye(32)[:, :2], tolerance=1e-5)
engine = ConservativeTensorComputer(mesh, basis)
j = engine.flux(f)
d0, d1 = mesh.differentials()
assert np.max(np.abs(d1 @ j)) < 1e-12
u, certificate = engine.response(0, f, tolerance=1e-8)
transfer, defect = engine.adapt(f, tolerance=0.02)
```

For production use EN must supply physically meaningful sources and conserved
operators, CCANN must predict encoded potentials rather than independent flux
values, and DNC must store compatible shared bases, gauge conventions and
certificates. This interface does not perform those integrations yet.
Nonlinear N-representability, PSD, electronic antisymmetry, gauge curvature,
energy/force consistency, dissipative dynamics, and an efficient general
Hodge coarse solver are additional constraints, not consequences of Stokes.

## Validation

Run `pytest tests/test_perc_stokes.py` in the installed Pattern environment.
The lightweight CPU environment lacked pytest and Torch; all 15 tests
passed under the standard-library unittest runner of the same test file,
including the growing-width separator-rank obstruction.
Run `python benchmarks/benchmark_perc_stokes.py` in an installed environment.
The manufactured benchmark (32 exponentially weighted channels) retained 12
channels at each of 289, 1089, 4225, and 16641 vertices. The screened operator
needed 83 iterations for absolute operator error below 1e-8 at every size;
the full-field error is dominated by the separate channel truncation.
Nilpotency and commuting restriction defects were zero, conservation residual
was at most 1.12e-15, and the normalized full response error stayed below
its residual-plus-truncation bound. On strips of width 4 and 16 to 1024
time vertices, direct elimination depth increased from 4 to 10, with
relative residual below 2.6e-16. Full machine-readable results are in
`benchmarks/perc_stokes_results.json`. These are manufactured-data
experiments, not molecular, GPU, or wall-clock scaling benchmarks.

## References

- Arnold, Falk, Winther, *Finite element exterior calculus, homological
  techniques, and applications*, Acta Numerica 15 (2006), DOI
  10.1017/S0962492906210018 (commuting projections and compatible complexes).
- Bebendorf and Hackbusch, *Existence of H-matrix approximants to the inverse
  FE-matrix of elliptic operators with L-infinity coefficients*, Numerische
  Mathematik 95 (2003), DOI 10.1007/s00211-002-0445-6 (elliptic blockwise
  inverse approximation under specific assumptions).
