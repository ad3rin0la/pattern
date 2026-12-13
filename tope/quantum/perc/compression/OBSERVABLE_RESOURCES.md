# Observable-constrained MPS resource optimization

The new selector consumes MPS/TT cores and arbitrary compatible MPOs. No
full state or global operator matrix is formed. It uses normalized expectation
values as independent hard constraints, with an optional relative
wavefunction-norm constraint. It can produce one shared plan or separate
plans per observable. These are not necessarily interchangeable quantum states.

Resource vector (fixed mode ordering):
- geometry: normalized consecutive distance times log2 bond rank;
- topology: normalized mean-width-weighted hyperedge cut fraction times log2 rank;
- correlation: normalized supplied pair-weight cut fraction times log2 rank;
- algebraic: core coefficient count relative to the canonical reference.

Gaussian mean width is exact on collinear sets and estimated for other cells.
The geometric and separator costs are proxies, not evaluations of arbitrary
spectral points. Correlation weights are resource weights, not accuracy
guarantees: specify spin, RDM elements, particle number, symmetries, etc. as
MPO constraints when required. Mode ordering and fermion operator conventions
are fixed; truncation does not enforce particle-number or spin sectors.

The solver uses QR canonicalization, individual rank-capped SVD truncations,
and direct MPO contractions. It returns a resource Pareto frontier among
evaluated feasible candidates and a weighted minimum. It exhaustively searches
the finite cap grid when that fits the candidate budget, otherwise uses a
bounded descending beam. No global optimality beyond this finite search is
claimed. A missing feasible candidate raises ValueError. Search costs and
memory are not included in the reported core-storage proxy.

```python
from tope.quantum.perc.compression import (
    Observable, optimize_observable_resources,
    optimize_independent_observables,
)
targets = [
    Observable("energy", hamiltonian_mpo, 1e-5),
    Observable("spin", spin_correlation_mpo, 1e-4),
]
plan = optimize_observable_resources(
    reference_mps, orbital_positions, targets,
    cells=interaction_cells, correlation_weights=mutual_information,
    rank_caps=(1, 2, 4, 8, 16, 32),
    tensor_tol=1e-3, max_candidates=256,
)
print(plan.selected.ranks, plan.selected.errors, plan.selected.costs)
```

The targets must use the same physical dimensions and orbital ordering as the
reference. Tolerances use each operator's units. Reference accuracy must be
established separately; the audit measures compression error only. Forces
represented by supplied fixed-geometry MPOs do not imply conservative dynamics.
This is an offline selector with discrete rank changes; smooth chart blending
and derivative terms remain future integration work.

## Local tests

Four standalone tests passed using PyTorch 2.10 CPU: 12-site GHZ shared and
independent plans, wavefunction constraint and infeasibility, complex-valued
coherence, and non-product MPO. The reference module blob matched the tested
local source. Full repository integration/CI has not been run.

GHZ(12), rank caps (1,2), tolerances 1e-9:
- ZZ-only: 24 coefficients versus 88, rank one, zero measured ZZ error,
  relative state error 0.70710678.
- X^12 and joint ZZ/X^12: 88 coefficients, rank two, zero measured target
  errors and zero discarded singular-value norm.
- These are synthetic tests, not molecular validation or wall-clock speedup.
