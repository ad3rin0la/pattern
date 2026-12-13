# Cached Wigner environment engine and integral-direct density channels

Experimental real-valued SU(2)×U(1) tree DMRG. The existing API can opt into
`engine="compiled"`; prior backends remain unchanged.

## Implementation

- `compiled_wigner.py`: deterministic fusion-task schedules using cached 9j
  coefficients, opt-einsum contraction-path compilation, analytic bilinear
  pulls (no autograd), cache invalidation for affected upward/downward
  messages, reduced matrix-free Lanczos, local block-factor metric, optional
  explicit mixed-canonical gauge, and local projected response-state targeting.
- `direct_integrals.py`: real restricted FCIDUMP reader and integral-column
  provider, pivoted Cholesky over unordered spatial pairs, spin-summed
  one-body complementary-channel MPO automaton, factor-square component
  Hamiltonian, explicit rounding reports and workspace caps.
- `benchmark_compiled_wigner.py`: reproduce timing; optional bounded FCIDUMP
  calculation (diagnostics only by default).

A local effective action uses analytic contractions with left/right reduced
operator blocks and the adjoint of the environment above the active node.
The real bilinear form is differentiated analytically with respect to each
of its two tensor factors; the mean of the two pulls is a symmetric action.
The path cache is keyed by contraction equation and shapes. New topology or
block dimensions require new Environment objects. During a sweep, updating a
node invalidates upward messages for ancestors and downward messages for
complements containing that node. This is a reference Python scheduler with
compiled numerical contraction paths, NOT a fused native C++ kernel.

Identity environments are scalar tensor operators; the local norm of each
fusion block is a tensor product of three multiplicity Grams. The solver
whitens each factor independently (null directions removed), avoiding the
full local norm and Hamiltonian matrices. An explicit canonical-center gauge
is available for nonsingular sector metrics. Two-node expansion uses the
existing fusion-edge identity expansion and invokes the new matrix-free
solver; the identity expansion is still materialized locally and capped.

For orthonormal real spatial orbitals with chemists' ERIs, write
`(pq|rs) ≈ Σ_x L_x[p,q] L_x[r,s]`. Then
`H = E_core + E(h - Σ_x L_x@L_x/2) + Σ_x E(L_x)^2/2`, with
`E(A)=Σ_{pqσ} A[p,q] c†_{pσ} c_{qσ}`. The one-body MPO propagates parity
and complementary endpoints, without generating hopping monomials. Each
squared component has its own local MPO and is rounded separately; no giant
summed MPO is formed. This is spin-scalar density factorization, not the full
QC-DMRG complementary-operator algebra. Factor squares can still have large
local virtual dimensions. A column provider may compute integrals on demand;
FCIDUMP stores sparse records rather than a four-index dense array.
The PSD residual diagonal bounds residual entries under the PSD assumption;
`2*n**4*residual_max` is a conservative many-body operator-norm upper bound
excluding floating-point effects. MPO rounding reports use Frobenius tails
and a one-body operator norm bound. A finite residual or MPO tolerance is
not itself an energy accuracy guarantee. The adaptive driver's default audit
reference is the best solved state for the factorized H; provide an external
reference if auditing against the original H. Reordering uses existing
local FSWAP SVD tolerances, not included in the construction error bound.

Response targeting solves the projected Sternheimer equation at a stationary
local Ritz state for a perturbation preserving target N,S,M. The returned
response shares the ground state's other tensors. A common isometric subtree
basis is required for state-averaged RDM truncation; each state's lost norm is
independently audited. This is a local tangent response, not a full globally
optimized response MPS or Cartesian nonlinear response solver. Norm-loss
acceptance alone does not certify response properties; re-audit observables.

CPU operations use PyTorch threading; optional CUDA contractions transfer
vectors to/from the CPU SciPy Lanczos solver. CUDA is untested (no device in
local environment). No multi-GPU scheduler or native distributed execution.
Cache memory can still be substantial; local MPO square/total storage caps
are enforced, but arbitrary einsum intermediate sizes are not globally capped.

## Usage

```python
from tope.quantum.perc.compression import IntegralColumns, integral_direct_dmrg
source, meta = IntegralColumns.fcidump('FCIDUMP')
result = integral_direct_dmrg(source, orbital_positions,
    target=(meta['electrons'], 0, meta['twoM']), factor_tol=1e-9,
    cap=2, compression_caps=(1,), sweeps=4, local_limit=256,
    rotation_budget=1, two_node_budget=1,
    mpo_options={'max_elements': 2_000_000, 'max_total_elements': 10_000_000})
```

`orbital_positions` are orbital centers, not atomic coordinates. Index
coordinates are a proxy only. For diagnostic analysis of the full iron-sulfur
FCIDUMP (obtain separately from Li–Chan):

```bash
python -m tope.quantum.perc.compression.benchmark_compiled_wigner --fcidump fe2s2
```

Add `--execute` only with appropriate resources; no full CAS convergence is
claimed. The source archive factorization was evaluated independently in JS
through a GitHub connector because the local runtime could not resolve the
raw GitHub host. It requires all 210 pair factors at 1e-8. Fe2S2 CAS(4e,4o)
MPO was verified against independent FCI sector matrix and expectation; the
compiled sweep timed out. Full CAS(30e,20o) DMRG is not executed. See JSON.

27 standalone tests passed (10 new + 17 prior). Full repository CI and GPU
performance tests remain outstanding. Small six-spin timing is a single run
per backend on one CPU thread, not a statistically robust large-system
speedup. The previous magnetic backend remains faster on that benchmark.
