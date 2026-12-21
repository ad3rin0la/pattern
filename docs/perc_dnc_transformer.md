# PERC DNC–Transformer electronic response controller (reference)

This extends the **existing** charge-block DMRG/response implementation
from PR #25. It does not replace the Torch GyroMemory or the generic
SU(2) solvers. It does not modify the PERC-CCANN or MLIP energy surface.

## One controller, three heads

* Orbital tokens contain spin populations, path position, optional caller
  environment descriptor, and spin-resolved particle counts per orbital.
* Sparse multi-head Q/K/V attention uses the incidence graph of the orbital
  complex (default: adjacent orbital path). A separate screened Hodge
  inverse acts on 0-cochain token features using the existing ScreenedHodge
  operator, with residual/tolerance metadata. This is geometric routing,
  **not** a substitute for the electronic resolvent.
* Memory cross-attention has separate read Q/K/V projections. Soft slot
  weights score source-sensitive keys. The selected values are executable
  charge-resolved MPS generators, not predictions of energy or susceptibility.
  Key descriptors include heuristic charge, spin and nonlocal operator
  character. Optional explicit source support weights override the gauge-
  dependent local MPO support heuristic. This is within a caller-versioned
  frame, not a claim of orbital permutation or gauge equivariance.
* A reverse-attention write head pools orbital tokens weighted by native
  MPS transition-density participation. A sigmoid gate updates **keys** by
  convex interpolation, never erases/adds quantum states elementwise.

For a projected problem with independently audited reference:

    B = Q O_j |ground>
    X = sum_lambda Phi_lambda C_lambda,j
    (H_r - E S_r) C = B_r
    G = 2 Re(B_r^* C)
    R = B - Q(H-E) X

A warm-only projected solve first checks the retrieved basis. If its
full represented residual exceeds tolerance, a second trial reserves basis
space for new source/residual generators; if necessary, a cold native
response solve follows. All successful predictions are native solver
results. Missing or stale slots never imply a zero response.

Memory operations are snapshot/propose/validate/commit with a version
check and a mutex. Keys have bounded norm; MPS values are copied,
normalized and sector-validated. Compatibility requires a hashable
explicit orbital-frame identifier, length and (N_up,N_down) sector.
Duplicate MPS values are detected by phase-invariant overlap. New slots
are allocated under capacity and array-byte budgets; least-recently-used
and least-read entries are evicted deterministically. A parent slot
records a sparse temporal write dependency, pruned on eviction.
Only converged native response results passing the requested residual
tolerance write. If a maximum susceptibility bound was requested, the
wrapper also requires this bound and a supplied independent positive
gap. The conditional bound is for the represented projected problem,
not exact molecular integrals or approximate reference-state errors.
The memory is in-process; arrays/metadata are not serialized.
Byte accounting excludes Python container overhead and temporary workspaces.

## Public API

```python
from tope.quantum.perc import (
    PERCSolver, DNCTransformer, GeneratorTransformer, GeneratorMemory,
    ChargeMPO, density_sources, transfer_sources,
)

solver = PERCSolver()
engine = DNCTransformer(
    controller=GeneratorTransformer(width=12, heads=3),
    memory=GeneratorMemory(capacity=64, max_bytes=32_000_000),
    top_k=24,
)
op = ChargeMPO.hubbard(4)
ground, _ = solver.solve_electronic_field(op, [1, 2, 1, 2], max_rank=16)
sources = density_sources(4) + transfer_sources(4, [(0, 1), (2, 3)])
answer = solver.solve_dnc_response(
    op, ground.state, sources, engine=engine, frame="fixed orbital ordering v1",
    max_rank=16, max_basis=32, tolerance=1e-8,
)
if answer.diagnostics["accepted"]:
    susceptibility = answer.response.susceptibility
# Repeat at the same explicitly aligned orbital frame; set write=False for
# immutable read/evaluation. A changed orbital gauge requires a new frame key.
```

The controller is advisory and independent of molecular energy/forces. No
history-dependent parameters are inserted into the PES. Force validation of
an adaptive learned energy is a separate task, not established here.

### Trainable routing head

Set `collect_training=True` on an accepted solve with compatible slots.
The resulting `diagnostics["training"]` is a batch of query/key descriptors
and soft target relevances proportional to

    |sum_lambda <slot_i|Phi_lambda> C_lambda,j|^2

These targets come from the **audited native correction vectors**, not
from a neural guess. Ignore zero-response/unrepresented rows.
Fit only the Q/K retrieval projections explicitly, outside physical
evaluation:

```python
batch = answer.diagnostics["training"]
if batch is not None and len(batch["queries"]):
    losses = engine.controller.fit_read_head(**batch, steps=30, learning_rate=.5)
```

The reference implements an analytic gradient of soft cross-entropy through
the read attention and validates it against central finite differences.
Hard top-k, MPS rank selection, allocation and eviction are intentionally
discrete. The backbone, Green projection, and write head are initialized
but not jointly trained. No full differentiable DNC trajectory, learned
CCANN weight generator or GPU path is claimed. Physical controller labels
can be consumed by PERC-CCANN training/advisory routing without changing
its scalar energy evaluation, but a trained CCANN adapter is not included.

## Reproduce CPU validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python tests/test_perc_dnc_transformer.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python tests/test_perc_correlation_field.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python tests/test_perc_symmetry_blocks.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tope/quantum/perc python benchmarks/perc_dnc_transformer.py
```

Dependencies: NumPy, SciPy, SymPy for standalone tests. Repository-wide
Torch imports and CUDA tests are separate. Sparse site attention is
O((N+E)d) in contraction work for fixed widths, plus the screened Green
iteration count and O(Nd^2) projections. Content read evaluates all
compatible slots within the bounded capacity (not an ANN index). Reverse
writes use O(Nd) per generator plus actual MPS contractions and duplicate
checks. The native response solve still controls cost. No universal
constant generator rank, speedup, large molecular transfer or energy/force
certification follows from the small Hubbard examples.

## Measured integration results

Six new CPU tests passed, in addition to all 16 existing correlation-field
and symmetry-block tests. The read-head finite-difference discrepancy
was below 1e-9 for the sampled parameters. Synthetic soft-label loss
decreased 1.41005 -> 0.29966; audited dimer correction-vector routing
loss decreased 1.01928 -> 0.84872 in 30 updates. These are tiny training
examples, not held-out molecular training results.

After 1,000 repeated certified commits with a two-slot cap, metadata
and tensor arrays remained within budget (640 bytes); stale versions,
unresolved writes and mutations of snapshot copies were rejected or
isolated. A changed dimer hopping 1.0 -> 0.87 was solved in one
retrieval iteration and independently compared to a cold native solve.
A one-slot retrieval failed its residual check (1.4142) and was refined
to 1.20e-15; an unrelated transfer-only basis under a two-generator
budget failed both retrieval and refinement (0.46194) and then passed
cold computation (5.95e-16).

Single-run CPU benchmark (time includes controller, response audits and
cold memory commit, excludes ground state optimization; other tests were
running in the same environment, so interpret timings as illustrative):

| Hubbard sites | Sources | Cold iterations | Warm iterations | Cold seconds | Warm seconds | Warm/cold susceptibility difference (2-norm) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 1 | 1 | 0.0422 | 0.0308 | 1.80e-16 |
| 4 | 10 | 6 | 1 | 30.60 | 9.05 | 1.63e-15 |

The four-site warm response used 26 generators (103,488 bytes of stored
arrays), residual 4.75e-14. The cold response used the same final rank.
This demonstrates reuse of a discovered subspace, not size-independent
rank. Exact timings and attempt logs are in the benchmark JSON.
