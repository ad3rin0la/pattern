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
