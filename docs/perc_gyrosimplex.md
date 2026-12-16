# Logical gyrosimplexes for PERC

This experimental layer represents a selected family of quantum observables.
It reads existing PERC-EN tensor trains and uses ATG-CCANN geometry. All
entry points are opt-in. The Hamiltonian, time integrator, error controls
and learned energy model keep their existing behavior.

## Accumulate before projecting

For an interior vertex r, define gamma = 1 / sqrt(1 − r·r). Each message
carries all d+1 components of m gamma (1, r). Add messages in one operator
frame with a common weight scale. Projection divides the spatial part by
the first component. This gives positive mixture probabilities proportional
to m gamma, which in general differ from m.

```python
import torch
from tope.quantum.perc import gyro_sum, invariant_mass, project, spin_density

v = torch.tensor([[.8, .1, 0.], [.2, .4, .3], [-.2, .1, .6]], dtype=torch.float64)
m = v.new_tensor([.1, .25, 2.])
parts = torch.stack([gyro_sum(v[:2], m[:2]), gyro_sum(v[2:], m[2:])])
total = parts.sum(0)
torch.testing.assert_close(total, gyro_sum(v, m))
torch.testing.assert_close(total, gyro_sum(project(parts), invariant_mass(parts)))
rho = spin_density(project(total))
```

The sum broadcasts leading axes of `(..., M, d)` and `(..., M)`. Zero
messages can be accumulated. Project only nonempty totals. Use float64
near the boundary. The lift rejects pure states because gamma diverges.
A pure logical state can still be used with `spin_density` or as a fitting
target. No epsilon is silently added. Extremely large relative weights or
nearly lightlike sums can exceed the available floating-point precision.

`boost(S, u)` acts on homogeneous coordinates. A common boost followed by
projection agrees with filtering a qubit by the positive square root of
its filter density. In the small dense reference path, `spin_density`
checks traceless Hermitian Clifford generators and defaults to X, Y, Z.
For coherent states, `coherent_density(V, L)` computes the trace-normalized
product (V L)(V L)†, preserving the off-diagonal terms of W = L L†.
A convex mixture alone cannot recover lost relative phases.

## Connect to PERC

* `logical_bloch(state, ("XIIII", "YIIII", "ZIIII"))` traces the first
  qubit of a five-site tensor train against three Pauli operators. An I
  can span a nuclear mode of arbitrary dimension. Pairwise anticommuting
  nonlocal strings also work. This retains only the selected expectations.
* `gyro_field(plan, positions, masses, vertices, coefficients, kmax=4,
  r_on=.5, r_off=2.)` returns one homogeneous tensor per plan cell. Each
  row of the coefficient matrix acts on the hyperradius, constant and two
  invariant angular features at this cutoff. Pass one chart shared by all
  sites or a chart per site in the same frame. Each site's prior is split
  across active incident cells in proportion to the smooth gates before
  multiplying by exponential weights. This conserves the site contribution
  for cell-independent logits. Closure-only and screened cells contribute
  zero. A common shift of every intercept rescales every message together.
  Local shifts change relative contributions. Live logits that overflow
  or underflow are rejected.
* `kraus_transport(X, K)` applies a sum of positive operator contributions
  without normalizing. Supply a PSD operator and Kraus matrices with shape
  (count, output dimension, input dimension). The caller chooses whether
  the map preserves trace. `face_distance(parent, face, K)` compares the
  normalized restriction to the shared marginal. A local check cannot
  certify a global many-body state.
* `fit_chart(vertices, target)` minimizes squared Euclidean error over
  simplex probabilities with SciPy SLSQP and converts them to m by dividing
  by gamma. For a common spin factor the trace distance equals half the
  Euclidean residual. The returned dual gap bounds the optimization error
  in half squared Euclidean loss. `refine_chart` adds the worst training
  sample and prunes redundant samples with a fresh check. It raises if the
  vertex budget is exhausted. These offline fits allow redundant vertices
  and general convex hulls. They do not implement mesh triangulation.

Autograd covers the fixed-chart field and density construction. The tests
compare a toy observable derivative with a central difference and check
translation invariance, overlapping four-body cells and force gradients.
Fitted molecular forces, orbital response, sheaf optimization, tensor
compression and carbonic anhydrase dynamics remain outside this prototype.

## What the numerical controls show

Run the [benchmark](../benchmarks/perc_gyrosimplex.py) from the repository
root. The [saved results](../benchmarks/perc_gyrosimplex.json) include
all time samples, solver bounds, fit errors, timings and environment details.

```sh
python -m benchmarks.perc_gyrosimplex
python -m pytest -o addopts='' -q tests/test_perc_gyrosimplex.py tests/test_perc_atg_ccann.py tests/test_perc_en_ccann.py tests/test_perc_hyperspherical.py tests/test_perc_energetic_sheaf.py
```

The [four-mode pyrazine model](../benchmarks/perc_en/molecular/pyrazine.py)
uses four levels per mode and two electronic states, giving 512 amplitudes.
Two 4 fs PERC-EN runs use the original excited state and a coherent
(1, i)/sqrt(2) electronic state. Both start in the modal ground state.
The reference uses full-space sparse matrix exponential action for the same
finite Hamiltonian. Over eight post-step samples per run, the largest
readout entry error against a dense partial trace of the same tensor train
was 8.33e-16. The maximum reduced-state trace distance to sparse evolution
was 7.03e-7 for the excited state and 4.81e-6 for the coherent state.

### Representation capacity

Charts start with 0.5 and 4 fs vertices. Discovery uses 0.5, 1.5, 2.5, 3.5
and 4 fs with a 1e-7 training tolerance. The pure initial state is excluded.
The times 1, 2 and 3 fs are withheld from discovery. Each reconstruction
fits its weights to the target state, so this measures chart capacity.

| Initial state | Selected times (fs) | Endpoint chart max distance | Refined max distance |
|---|---|---:|---:|
| Excited | 0.5, 2.5 | 0.02768 | 1.98e-16 |
| Coherent | All five training times | 0.64869 | 0.12057 |

The excited-state reduced trajectory lies almost entirely on the population
axis. The coherent case traverses a curved path. Even the enlarged fixed
convex hull misses intermediate phases.

### Interpolation without target fitting

A separate test estimates each withheld midpoint from its two neighbors
0.5 fs away. It uses either equal probabilities (affine) or equal m
(gyro). For rotating-frame interpolation, each neighbor is transported to
the midpoint with exp(−i H₀ Δt / ℏ) using the fixture's bare electronic term.
The values below are maximum trace distances to the withheld TT readouts.

| Initial state | Fixed affine | Fixed gyro | Rotating affine | Rotating gyro |
|---|---:|---:|---:|---:|
| Excited | 0.00687 | 0.00885 | 0.00687 | 0.00885 |
| Coherent | 0.12082 | 0.16729 | 0.00995 | 0.01245 |

Phase transport gave the largest gain. Equal probabilities produced the
smaller maximum error in both runs. Keeping the homogeneous representation
allows either choice by setting m proportional to the desired probability
divided by gamma. Both neighbors are required, so this test measures
interpolation and provides no forward propagation guarantee.

### Algebra and cost

For 128 mixtures of 32 vertices, the smallest eigenvalue was 0.3029,
trace error was zero and both mixture and filter errors were below 2.24e-16.
A nonlocal phase readout on rank-two GHZ states matched the analytic
coordinates through 64 qubits using 504 complex TT elements at that size.
This is a structured state with a small bond rank.

Single-thread CPU timings use three warm-ups and medians of 11 reductions
or five logical readouts. With 256 to 65,536 pre-lifted vectors of dimension
3 or 32, the largest absolute difference between flat and tree reductions
was 3.47e-17. Rebuilding 16 blocks with invariant masses agreed within
2.78e-17. At 65,536 vectors of dimension 32, flat reduction took 1.94 ms,
the explicit tree took 2.29 ms, and full flat aggregation including lifts
took 16.77 ms. Flat summation was faster in all six CPU comparisons.
O(Md) work covers aggregation alone. These measurements establish neither
a GPU speedup nor a reduction in the cost of preparing the quantum states.
