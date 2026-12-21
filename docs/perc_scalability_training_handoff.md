# PERC correlated scaling, contraction execution and unified training

Repository audit: current default branch `claude/pattern` (2026-12-21).

## Architectural problems and boundaries

* `compression/su2_dmrg.py` builds a dense reduced local Hamiltonian and norm at each node; this scales poorly in the reduced local dimension.
* `compression/reduced_engine.py` provides matrix-free Hamiltonian action but its reference path constructs a dense local norm, and its reduced action uses autodiff during each Krylov application.
* `compression/compiled_wigner.py` uses an opt-einsum schedule and matrix-free local actions with factorized norm. It has unbounded intermediate allocations in contraction paths, Python loops over fusion tasks, repeated CPU-GPU transfers in Lanczos, and a SciPy CPU eigensolver. Its documentation explicitly says this is not a fused native implementation.
* `compression/direct_integrals.py` creates separate factor-square MPO contexts that can grow in operator rank and memory.
* `compression/tree_execution.py` holds resident device-native magnetic tensors but retains a dense local Ritz matrix. It is not interchangeable with the reduced-Wigner backend without matching operator/metric conventions.
* The training paths in `training.py`, `pareto_training.py`, `observable_training.py`, `hierarchical_training.py`, and `metal_training.py` have different record conventions and split requirements. `training_unified.py` begins normalizing label units and split metadata; adapters to the existing training loops remain separate work.

## Required solver work

1. Establish one canonical physical state/operator contract for charge, N, S, M, orbital gauge, basis, spin adaptation and total-energy reference. Preserve exact small-system agreement before replacing a backend.
2. Use `CompiledSU2` as the reference for matrix-free reduced action. Add device-resident Krylov (Lanczos/Davidson/LOBPCG appropriate to the metric), residual-based convergence, orthogonalization and restart, and avoid per-matvec GPU/CPU round trips.
3. Replace Python per-task contraction loops with grouped symmetry-sector, shape-keyed batched matmul kernels. Cache compiled schedules by chart fingerprint and tensor shapes; enforce a measured peak-workspace budget before evaluating a plan.
4. Reuse left/right/complementary environments across nodes, terms and multiple perturbation solves; bound the cache using eviction and release stale charts promptly. Compare full operator Schmidt and factor-square MPO compression against physical complementary P/Q/R operators.
5. Support canonical-gauge two-node updates and enrichment/truncation with separately reported discarded weight, energy residual, particle/spin leakage and observable error. Never interpret an internal high-cap variational state as an external exact reference.
6. Add reproducible profiles for active-space growth (number of orbitals/electrons, MPO ranks, bond dimensions, sector multiplicities, matvec count, peak resident memory, host transfers and convergence).
7. Establish independent reference comparisons on hydrogen chains, carbonic anhydrase first, Fe2S2 regression, and staged nitrogenase active spaces. Report convergence failures and timeouts as failures, not speedups.

## Required training work

1. Route all label adapters through `training_unified.normalize_record`; preserve the original per-model semantics (notably force sign and masking) and reject incompatible Hamiltonian/basis/fidelity conventions.
2. Define a typed batch with atom counts, geometry, units, reference context, family split, charge/spin, fidelity and optional electronic density/correlation targets.
3. Supply a shared `fit/evaluate/predict` protocol around the existing `PERCMLIP`, `PERCCCANN`, `MultimodalPERC`, observable and hierarchical models. Do not hide unavailable labels, differentiation requirements or chart-dependent forces.
4. Centralize data-version fingerprints, stable family split assignment, checkpoint metadata, prediction audit and confidence-calibration protocols.
5. Keep energy/force losses conservative. Verify negative energy gradient equals force, including chart switching and geometry-conditioned electronic features.
6. Benchmark optimizer conflicts, throughput, memory, held-out molecule/reaction families and calibration. Avoid reporting any untrained reference-MLIP as accurate.

## Acceptance gates

* Numerical parity with independent FCI and small DMRG fixtures at fixed tolerances for energy, spin, RDMs and analytic forces.
* Reproducible scaling plots with both time and peak allocated memory; comparisons must control accuracy, hardware and initialization.
* No dense local Hamiltonian construction in the scalable solver, no per-Krylov host round trips on CUDA, and a bounded execution-workspace planner.
* Unified records load into at least two distinct training families with identical energy/force conversions and family leakage prevention.
* Tests, benchmark output and CI pass on CPU. GPU claims require actual GPU CI and recorded timing.
