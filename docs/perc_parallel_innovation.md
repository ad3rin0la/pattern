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
