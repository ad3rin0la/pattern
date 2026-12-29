# Parallel PERC response prototype

The opt-in entry point is parallel_step in tope/quantum/perc/parallel_innovation.py.
Pack G groups of N regional columns in group-major order with D unknowns per
column. Each group must share an aligned basis, symmetry sector and real SPD
response operator. Separate different operators even for identical residuals.
Remove gauge modes or shift a Hodge Laplacian before use.

The small untrained Generator uses directed sparse cell attention, equal-size
attention blocks, content reads and Gaussian/sine coordinate features. Include
physical coordinates in features. It returns a trial state and memory proposals.
Commit the returned memory only after physical acceptance. This is a subset of
DNC addressing without temporal links, allocation or learned write gates.
Repeated GPU scatter sums may round differently. The electronic solve is
detached, so train the generator separately against trusted states.

Each grouped residual SVD selects a capped numerical rank by Frobenius tail.
The coarse space plus block Krylov space gives a Galerkin correction. Check
every reconstructed column against its original equation and solve failed
columns directly. Non-diagonally-dominant groups pay for Cholesky validation.
The method stores dense operators and synchronizes for rank buckets and fallback.
A small residual bounds state error only with an inverse norm bound.

Forces use the stationary derivative of sum(x^T A x/2 - x^T b), with A and b
built from the same differentiable local coordinate copies. Contributions to
shared atoms add. Only sum physically additive terms. Include coupling and
double-counting corrections externally. Finite residual implies approximate
stationarity. This is not a full molecular energy or force provider.

fragments schedules independent sector_dmrg jobs on CPU threads separately.
Check sweep convergence before physical use. Control BLAS threading to avoid
oversubscription. No automatic mapping from fragment MPS to response RHS is
assumed. Existing MD and DMRG defaults are unchanged.

Run from repository root

    python3 -m pytest -o addopts='' -q tests/test_parallel_innovation.py
    python3 benchmarks/perc_parallel_innovation.py

CPU example with four Torch threads, median of seven after warmup, two
96-dimensional shifted complete graph Laplacians with 128 RHS each.

| Input residual rank per group | Retained | Direct fallback columns | Gated ms | Direct ms |
|---|---|---|---|---|
| 0 | 0 | 0 | 0.838 | 0.144 |
| 2 | 2 | 0 | 1.895 | 0.123 |
| 8 | 8 | 0 | 2.149 | 0.120 |
| 96 | 8 | 256 | 3.362 | 0.133 |

Maximum absolute state discrepancy was below 5e-14. Timings cover correction
only with a supplied seed. These two-eigenvalue operators favor short Krylov
spaces. Dense direct solve still wins here. No CUDA or MPS performance claim.

## Temporal and molecular dynamics extension

Use InnovationProvider from tope.quantum.perc.innovation_md as the provider
for ResidentVerlet. The example in tests/test_innovation_md.py combines
device RHF with a separate artificial external polarizable bond contribution
in atomic units. It checks integration only. Avoid double counting RHF
polarization in actual models. PolarizableBonds uses independent isotropic
dipoles with no mutual induction, a fixed graph and no short-range damping.
It is not a transferable trained molecular force field.

TemporalGenerator extends the original Generator with independent per-cell
banks, differentiable usage, allocation, release, content and forward/backward
reads, and temporal precedence links. Storage for links scales as cells times
slots squared. Keep slots small. State lives in the accepted Verlet state.
Cell order, group assignment, symmetry and basis must remain fixed. Reinitialize
on changes. The caller supplies differentiable response operators, sources,
features, topology, and additional energy. The controller compares predictions,
last accepted states and zero by fresh residuals. It retains a rank-one source
when mixing seeds would destroy that structure. Only the stationary response
energy enters the potential. Prediction gradients are trained separately
through sequence_loss using validated teacher states.

portable_correct uses batched pivoted Gram-Schmidt and simultaneous conjugate
gradient recurrences. It requires real symmetric strictly diagonally dominant
positive systems. Failed columns are packed for refinement or raise on failure.
This path is selected automatically on MPS. Set tol for the precision in use.
Loop termination and rank selection synchronize with the host. CUDA and MPS
tests skip on unavailable hardware. Run the standalone benchmark with

    python3 benchmarks/perc_innovation_md.py --device cpu

A CPU example training 100 Adam steps on 16 parallel bonds and testing on 64
with shifted distances reduced uncompressed residual MSE from 0.079599 to
0.000124. Cold, exact replay and moved correction ranks were 1, 0 and 1
with no fallback. These collinear RHS already have rank one. Replay and the
rank guard account for this compression, not evidence of learned acceleration.

For small Hermitian fragment eigenproblems use block_discovery.discover.
Batched Ritz screening and residual pivots select independent full solves,
then compress the updated shared basis. Pass the returned basis into the
next call. At crossings supply independent energy ceilings or refresh=True.
The residual alone can accept an excited eigenstate. The cap bounds stored
basis width, not fallback solve count. This dense reference routine is
separate from CPU sector DMRG and the SPD trajectory provider.

    python3 -m pytest -o addopts='' -q tests/test_innovation_md.py tests/test_parallel_innovation.py tests/test_perc_resident.py tests/test_perc_compression.py tests/test_perc_state_continuation.py

## Joint histories

Use JointHistoryProvider from tope.quantum.perc.joint_history as a Verlet
force provider or call energy, force, history = provider(positions, history)
with history initially None. The builder maps coordinates to a differentiable
Hermitian tensor [additive region, bead, dimension, dimension] and a lower
bound on the second eigenvalue per block. Supply None for exact reference
mode. A bound from a reference eigenvalue minus a perturbation operator
norm is valid by Weyl's inequality. An overestimated lower bound can silently
accept excited states. Use a separate provider and history per aligned sector.
Seeds may include transferred generator vectors in that same fixed frame.

The energy sums regions and averages beads. Include all position dependence
in the builder. Supply nuclear terms, ring springs and sampling separately.
For accepted projected states with Rayleigh value E, residual norm r and
second eigenvalue bound L > E, Temple's inequality gives energy error at
most r²/(L-E). The state angle sine is at most min(1,r/(L-E)).
For a simple ground state, multiply this sine by twice the operator norm
of each Hamiltonian derivative for a componentwise force error bound before
aggregation. Exact solves are treated as exact up to numerical precision.
These pointwise diagnostics do not bound errors over unseen configurations.
Forces hold accepted states fixed and omit changes of the adaptive basis.
Check convergence independently near crossings and basis changes.

history.full_solves counts direct and full-dimension projected eigenproblems.
history.spectrum.projected records (batch size, dimension) per screening pass.
Full solves measure work beyond screening only when projected dimensions
stay small. All blocks still require Hamiltonian construction and evaluation.
See tests/test_joint_history.py for Hubbard and continuously varied examples.

### Adaptive paths and moving references

See tests/test_quantum_paths.py for an executable example using quantum_paths.py.

1. Run tree_reference on SU(2) product terms with a target sector and geometry.
   Inspect the returned DMRG audit. The reference engine contracts its chosen
   tree into physical order with fermionic signs. The default 1024-dimensional
   limit applies before contraction. The dense history Hamiltonian must use
   the same physical ordering and intended sector. Restrict both seed and
   Hamiltonian to the sector if the unrestricted ground state differs.
2. Fit ReferenceGenerator.loss on representative Hamiltonians using a single
   seed column. Freeze weights during production. Pass rotation=net to
   JointHistoryProvider for bead features shaped [P, features], or use a
   differentiable feature adapter. Discard history when changing weights.
   The generator makes a real skew rotation via exp(G-G.T). With a moving
   frame, cached basis columns are latent and reported states are physical.
3. RingSampler.run uses a fixed number of beads and adapts random-walk
   amplitude during warmup only. The builder receives [P,...]. Supply
   bead-averaged nuclear energy separately via external. The sampler uses
   Temple intervals to decide Metropolis tests and diagonalizes both paths
   for ambiguous moves. Correctness assumes valid spectral bounds, fixed
   deterministic energies and negligible numerical errors. Check mixing
   and convergence in bead count independently.
4. For Verlet, the rotation derivative includes basis motion at fixed latent
   span. SmoothTransition adds the derivative of a cubic switch between
   two smooth charts, reevaluating each from its fixed seeds. Neither method
   differentiates through discrete tree selection, rank changes or training.
   Keep chart spans fixed within smooth regions or use exact refresh where
   discontinuities cannot be avoided.

### Tensor-native history path

Use tree_history.reference to select a spin-adapted tree, then wrap the model
in Chart(model, device="cpu") or Chart(model, device="cuda"). The chart
compiles local Clebsch–Gordan maps. TreeProvider(chart, build, split=True)
accepts build(x) returning real Hermitian product strings or ordered MPOs,
one Hamiltonian per bead, all in the same format, frame and sector. Call
history = provider.evaluate(x, previous) with previous initially None.
Each history holds reduced node parameters and a shared tree. Do not mutate
the chart or its reference. Start a new chart after changing the topology,
site order or sector. No dense electronic state enters this path.

For split=True the derivative columns D are one-core replacements. The
projection uses D(DᵀD)⁺Dᵀ, retaining the radial direction because the
Rayleigh residual is orthogonal to it. The normal Gram includes both mixed
terms since tangent projectors can differ between beads. Pivoting on the sum
of component Grams treats the components as a direct sum. The default cheaper
screen pivots on the full residual Gram. Tangent projection uses independent bra and ket offsets in the
overlap. A mixed derivative applies the tangent metric to one vector.
Cross-history projections use directional derivatives of mixed contractions.
stationary_transport differentiates the energy gradient against one trial
vector per iteration. Both solve with zero-start MINRES, retaining a fixed
number of parameter vectors plus the contraction differentiation graph.
Only compatible right hand sides at stationary trees are supported for
singular gauge systems. The solver checks the actual residual against
atol + rtol times the RHS norm and raises ArithmeticError on failure.
The cutoff argument now controls relative residual tolerance rather than
spectral truncation. Near-null modes can require more iterations and yield
different solutions from a truncated pseudoinverse. The default iteration
limit is 512. Per-node Ritz matrices and history-by-history Grams remain dense. Product-string squares run in chunks. MPO virtual
bonds multiply. Per-call environment caches expire before parameter changes.

Pivot histories receive batched metric-whitened node solves. Stalled pivots
get a deterministic symmetry-compatible restart. Dependent beads may adopt
a lower-energy pivot state. All results face another variance check. Persistent
failures require a larger chart. Variance loses precision close to convergence.
Zero variance does not certify a ground state. Use independent sector checks.
For forces supply derivative(x) yielding (coordinate index, bead index,
derivative terms) including any moving orbital basis effects. These are
stationary Hellmann–Feynman forces. Use Chart.energy for differentiable
local predictions from LocalGenerator. Weights are not pretrained.

RingSampler(TreeRing(provider, lower, reference_energy), beta, mass, scale)
uses lower(x) as a certified lower bound on the second energy in the sector
and reference_energy(x) as a trusted scalar bead mean for ambiguous decisions.
An approximate reference can bias sampling. Supply a tensor-native oracle
to keep this path dense-free. Keep units, bead order and sector consistent.
CUDA runs contractions and batched reduced solves on device in float64.
Chart setup and operator preparation use CPU and pivot control synchronizes.

Run python3 -m benchmarks.perc_tree_history from the repository root.
The isolated benchmark uses native STO-3G integrals for the H2 stretch
(1.4, 3, 6 bohr) and linear H3+ with outer protons at ±2 bohr and the middle
proton at −0.5, 0, +0.5 bohr. The Cu4 example is an idealized alternating
spin-1/2 exchange ring, without fitted parameters. Dense diagonalization
appears only in the small independent benchmark controls. Output columns
are system, point, total energy, absolute electronic error, pivot count,
and replay pivot count. This is an accuracy test, not a speed measurement.
