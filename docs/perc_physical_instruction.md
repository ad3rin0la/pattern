# Shared PERC physical instruction engine

Builds on the existing charge-block native DMRG/response and DNC–Transformer.
There is no new electronic solver. Use `PhysicalInstructionEngine` directly or
`PERCSolver.solve_physical_instruction(...)`. The controller never replaces
the represented Hamiltonian, the variational solve, or the residual audit.

## Instruction semantics

| Operation | Implementation |
|---|---|
| Compute | Cold native block-MPS response, with residual enrichment. |
| Retrieve | Re-solve projected response in the compatible remembered MPS basis; audit all current sources. |
| Communicate | Sparse Transformer/Hodge–Green read ranks the generator slots. The existing DNC may refine or fall back; elapsed cost includes these attempts. |
| Reconstruct | Seed native residual enrichment with the transported and/or same-chart temporal Krylov generators, reserving space for current sources. |

Training uses `explore=True`: evaluate available routes on the **same**
current problem, record actual residuals, basis sizes, iterations, wall times,
and train the four-action softmax policy on the cheapest accepted route.
The DNC read projections may also learn from physical correction/slot
overlaps. Inference tries routes in learned probability order with a mandatory
cold fallback when no proposal passes. Training is online, local, and
order/cache/timing-sensitive, not an independently generalizing performance
model. Write only after acceptance. A response magnitude certificate needs
an independently supplied positive projected spectral gap; a small residual
alone is not such a certificate.

## Shared operator and rank memory

`OperatorMemory` caches DF MPO construction, immutable compiled
charge blocks and exact-state matrix elements using numerical-content digests.
An altered integral, operator or state cannot hit a stale matrix-element key.
The byte/entry caps count retained payload (not total Python/device allocator
memory or temporary intermediate tensors). Native `SweepCache` shares the
compiled blocks and incrementally invalidates prefix/suffix environments as
two-site tensors change. Matrix-element scalar caching is not an exact
cross-geometry environment transfer.

`RankAllocator` learns from **independently ground-certified** native solves.
The prior converged rank initializes the next bond budget and per-charge
multiplicities prioritize the first guided two-site sweep. Unfilled slots are
filled with ordinary Schmidt channels; unrestricted sweeps follow even if
the guided sweep appears stationary. No learned charge exclusion is permanent.
A residual alone only establishes an eigenpair, not global ground-state
certification. The solver is still U(1) × U(1), with existing recoupling
utilities but not full reduced SU(2) production DMRG.

## Transport and temporal continuation

`OrbitalTransport.from_unitary(source,target,U)` factors a spatial orbital
unitary into adjacent complex Givens rotations; `from_overlap` uses the polar
factor of an effectively unitary target/source orbital overlap, rejecting
different active subspaces. The map convention is target coefficients =
U times source coefficients. Both spin channels are transformed; the lift
on two-site occupations is the exterior-power determinant, including
fermionic swap signs. Local gates never build an N-orbital determinant vector.
The actual MPS difference after each truncation is measured and accumulated
with the triangle inequality, plus final normalization error. Reject beyond
tolerance. This is a floating-point bound for the declared unitary, not a
certificate of geometrical orbital correspondence; the caller supplies the
overlap and orbital frames. Warm bases are subsequently audited on the new
Hamiltonian. Different dimensions/charge sectors require a new solve.

## CCANN chart generation and conservative evaluation

`FrozenCCANNWeights.fit(source_chart, train, targets, validation,
validation_targets, tolerance=...)` fits a compact linear chart from accepted
response descriptors to **independent teacher-provided named CCANN weights**;
hold-out maximum component weight error must pass. `generate` freezes
new weight arrays for an explicitly matching source ordering.
`PERCCCANN.predict_frozen_weights(z,r,weights)` uses functional parameter
replacement without mutating the model. Forces are the negative autograd
gradient of the same scalar with held-fixed weights. No history-dependent
weights are placed on the ordinary PES. Holding a frozen chart fixed does
not prove transfer, energy/force accuracy, or conservative chart switching.
Teacher weights and molecular force labels are not provided by the benchmark;
the test checks the supervised weight mapping on manufactured weight labels.

## Device backend

Optional `DeviceGeneratorTransformer(device="cuda")` implements PyTorch
read attention; projections and descriptor arrays are digest-keyed and
retained on the selected device. `DeviceMemory` retains native charged
MPS blocks, with compiled-key-join device overlap. Accepted generator
writes mirror blocks into this bounded cache. GPU memory is not used for
native CPU DMRG sweeps, Hodge solves or response residual certification;
this is a first device boundary, not end-to-end CUDA acceleration.
PyTorch CPU/CUDA parity test runs when available, skipping explicitly otherwise.

## Benchmarks

Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc \
  python tests/test_perc_physical_instruction.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc \
  python benchmarks/perc_physical_instruction.py --operator-rank 40
```

Hydrogen benchmark uses contracted 1s STO-3G Gaussians at 1.4 bohr,
Löwdin orthogonalization and a small Coulomb pair matrix eigendecomposition
for DF factors. It does not construct full electronic vectors. The
pair-matrix integral oracle is deliberately small (even H2–H8); not a
linear-scaling integral engine. One charge, one spin and one transfer source
are measured. Correlated response singular values characterize the finite
source-to-correction map, not a general interface rank theorem.

Molecular inputs must be trusted, physical orthonormal active-space NPZ files:
`h[n,n]`, real symmetric `factors[Q,n,n]`, scalar `constant`,
`occupations[n]` (0/up/down/double encoded 0/1/2/3), provenance string.
Use `--ca file.npz --fe2s2 file.npz --nitrogenase file.npz`. Dataset dimensions
are CAS(6e,6o), CAS(30e,20o), CAS(54e,54o), respectively. Alternatively pass real restricted FCIDUMP files directly. Their Coulomb
pair entries form a sparse operator and pivoted Cholesky yields symmetric
DF factors; the rank cap rejects unresolved factorizations. The residual
packed-pair trace conditionally bounds the full-Fock integral error by
8 times the pair dimension times the trace, assuming a positive-semidefinite
Coulomb matrix. The resulting conservative estimate is added to the MPO
truncation estimate. This is a numerical estimate, not interval verification.
The harness does not generate embedded active spaces or guarantee large
FCIDUMP execution within the current dense-local MPO allocation cap.
Existing repo manifests in `benchmarks/nitrogenase/verified_hamiltonians.json`
document Fe2S2 and FeMoco inputs; the raw large integrals are not committed.
The CA geometry alone is not a correlated electronic Hamiltonian.
Do not substitute synthetic or extended-Hückel controls for these datasets.

The benchmark reports unresolved MPO compression rather than accepting an
eigenpair of an inaccurate represented operator. All residual/rank bounds
are finite calculations in floating point and are conditional on supplied
DF factors and numerical tolerances. No size-independent operator or
correlation rank, ab initio conservative force accuracy, or GPU scalability
has been established.


Recorded CPU evidence (STO-3G, 1.4 bohr, three neutral perturbations):
- H2: energy -1.1372759436 Eh, operator-inclusive ground residual 1.46e-15,
  all four routes accepted, response residuals below 1e-15.
- H4: rank caps 16 and 40 failed the operator-inclusive error budget.
  At pre-symmetrization MPO cap 80, final MPO rank 92, MPS rank 16, energy
  -2.1394425491 Eh, operator-inclusive ground residual 3.79e-13. Cold
  response rank 31, residual 4.92e-8 (12 enrichment cycles, 1e-7 target).
  No H4 recall-speed or independent ground-energy bound was measured.
- No correlated CA, Fe2S2 or FeMoco calculation completed. Raw inputs and
  the native MPO storage caps must be addressed before that claim.
- Local test results: 4 instruction tests passed, 1 device test skipped
  (no torch); FCIDUMP H2 passed; 6 DNC, 11 correlation field, 5 block
  algebra regressions passed. CCANN frozen-model finite-difference test
  and GPU parity remain unexecuted locally.
