# Shared electronic symmetry-block backend

Migration of the charge-field DMRG path on `codex/perc-stokes-spacetime`:
the public ChargeMPS and ChargeMPO objects remain compatible. Internally
the sweeps use U(1) x U(1) sector dictionaries and precompiled joins of
compatible blocks. Numerical NumPy einsum paths are cached by expression and
shapes. The two-site effective action takes an allowed-sector vector only,
and the shared SVD selects Schmidt weights across all sectors. The
incremental environment cache owns a snapshot for one state/sweep; a pair
update invalidates only affected prefix/suffix entries. CompiledMPO is a
separate reusable operator snapshot for matrix elements and MPO-MPS action.

The dense local public compatibility arrays, Python scheduling, and NumPy
execution are intentional reference constraints. "Compiled" means cached
contraction schedules and BLAS paths; not C++/CUDA code generation. Existing
Torch spin-tree/geometry solvers remain independent; reduced F moves implement
Wigner-6j recoupling for equal external multiplicity shapes, with independent
CG checks, not full reduced SU(2) DMRG. No automatic fermionic tree reorder.

## Density fitting

`density_fitted_charge_mpo(h,L,constant=...,max_rank=...)` constructs
hbar = h - sum(L@L)/2 and H = hbar + sum(rho_Q^2)/2.
Each one-body factor is an exact fermion automaton with linearly many
open channels, shared across right endpoints. Factor-square multiplication
and sectorwise rounding avoid quartic integral enumeration. Squared
operator error <= delta*(2*rho_bound+delta) for a factor error delta,
rho_bound = 2 sum(abs(eigvals(L))). The MPO bound also includes rounding
and addition bounds. It is relative to supplied real symmetric factors,
not the underlying exact Coulomb integrals. Dense local MPO multiplication
is allocation capped, and Hermitian averaging can double retained rank.
There is no claim of uniform rank or measured molecular scaling.

## Block response

`PERCSolver.solve_electronic_block_response(operator, state, sources, ...)`
takes neutral Hermitian source MPOs; use density_sources (charge and Sz) and
transfer_sources (spin-summed Hermitian hopping). It returns shared
MPS generators, Ritz coefficients, susceptibility, residuals and convergence
history. No global determinant vector is used. The projected response
system is enriched by large residuals, with bounded generator rank; all
perturbations share one Ritz system. Full represented residuals are
computed as MPS sums with untruncated-rank canonicalization to control
intermediate allocation. Norms and certificates are floating point.
The susceptibility bound is conditional on a supplied independent positive
lower bound for the projected excitation spectrum, for the represented
MPO/reference problem only. Approximate deflated eigenvectors are audited
against a separate reference residual tolerance; their physical subspace
error is not included. Deflated low-energy contributions must be dealt with
explicitly by the caller. Neither an energy certificate nor forces for a
moving orbital frame are inferred from these response bounds.

ResponseMemory stores copied converged generators keyed by explicitly
specified orbital frame, sector and length; retrieved bases are only
warm starts, and current response residual is recomputed.

`PERCSolver.solve_density_fitted_field(h, factors, occupations, ...)`
exposes the new factorized entry point without changing the dense integral
default path. The existing integral-direct Cholesky factors can be supplied
in orthonormal orbital coordinates; upstream error is separate.

## Reproduction

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python tests/test_perc_correlation_field.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python tests/test_perc_symmetry_blocks.py
```

Dependencies: NumPy, SciPy, SymPy. The standalone CPU tests use the exact
repository modules, with small determinant oracles restricted to tests.
A complete package test (including Torch dependencies), GPU timings,
large molecular active spaces and remaining SU(2) solver integration
are not established by these tests.

## Local measured validation

11 pre-existing correlation-field regression tests and five additional
symmetry-block tests passed on CPU. The H2 STO-3G factorized calculation
gave -1.1372759436170654 Ha (MPO rounding bound 5.81e-16 Ha).
The four-site half-filled Hubbard U/t=4, ten-source response benchmark
used a shared basis that grew 8 -> 16 -> 23 -> 24 -> 25 -> 26 MPS generators
(maximum state rank 16). Maximum represented residual 3.80e-14;
susceptibility spectral error vs independent sector oracle 2.91e-15;
conditional bound 4.64e-13 with oracle gap lower bound. Warm reuse
converged in a single projected iteration. This tiny test does not
demonstrate response rank compression at large size.
