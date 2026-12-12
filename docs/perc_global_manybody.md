# PERC: global arbitrary-order combinatorial interactions

The global layer is not a pairwise potential. Pairwise Coulomb and dispersion
operators remain separate specialized kernels. The global combinatorial
model covers distinct-site cells of orders 2 through 6 on fixed hierarchies.

## Disjoint ownership and local/global partition

Each unordered atom subset has one owner: its smallest containing cluster.
For order k, a node owns C(n,k) minus the sum of C(n_child,k).
An occupancy block may contain multiple distinct sites from one cluster.
The global CP contraction computes elementary symmetric coefficients using
the polynomial product over all atoms, recursively merged at tree nodes.
It subtracts child coefficients to avoid duplicate ownership, and subtracts
the smooth local clique contribution for orders covered by the local model.
Orders above the local model's maximum are not subtracted. The complement
is exact for the chosen factorized tensor, not a claim that a learned CP
tensor equals the actual molecular Hamiltonian.

The model evaluates all supported orders, including mixed near/far cells.
Global rank and order gates are smooth; gradients include their derivatives.
The fixed hierarchy is part of the chart: rebuilding it during MD can
change the learned potential discontinuously. Use explicit smooth chart
transitions or retraining when changing group membership.

## Public API

```python
from tope.quantum.perc import GlobalComplex, MultimodalPERC, PERCSolver

chart = GlobalComplex.from_groups(groups, len(z))
model = MultimodalPERC(width=24, rank=4, order=3,
                      global_order=6, global_rank=8)
E, F, diagnostics = model.energy_forces(z, R, global_complex=chart)
# Train the model before making predictions. R in angstrom, E in eV.
# Training records must include fixed global_groups (consistent per family).
# A trained model can be bound to the existing PERCSolver interface.
```

global_order=0 preserves the prior local-only architecture and checkpoints.
A nonzero global_order enables a new trainable hierarchy head per fidelity.
Global diagnostics report each order separately; rank activity is a proxy,
not measured compute savings. The global readout is initialized to zero.
Native RHF/RKS/DMRG and other reference methods remain independent.

## Tensor operators

* Symmetric CP hierarchy: elementary-channel DP, no N^k materialization.
* General TT and Tucker: distinct-index symmetrized contractions using
  equality-partition inclusion-exclusion through order six. Their costs
  grow with Bell(k) and tensor ranks; intermediates can still be expensive.
* Tucker ordinary contraction: arbitrary mode count, core storage still
  scales exponentially in rank with order.
* Pair multipole operator: matrix-free approximate 1/r^p near/far blocks,
  differentiated from a fixed chart, with dense mode for reference.
* Connected cumulants and fragment Möbius inversion: subset/partition
  conventions must be defined consistently; the latter requires explicit
  independent subset calculations and charge/spin/basis choices.

The global learned residual uses CP products of modality-projected atom
features and bidirectional hierarchical incidence states. It is not a
general exact tensor solver for arbitrary electronic Hamiltonians. The
explicit Hasse helper operates on a supplied graded face-closed complex;
tree propagation operates on the fixed cluster hierarchy.

## Response and adaptive accuracy

HierarchicalResponse solves sparse linear frequency response using GMRES
with optional coarse aggregation and residual checks. Nonlinear response
uses mixed derivatives of A x + sum_k V_k(x,...,x)/k! = source and a
set-partition recurrence for orders up to six. Vertices are caller-supplied
symmetric multilinear maps. It is not automatically a quantum nonlinear
susceptibility solver. Frequencies, masses, damping and constraints must
use consistent units.

AdaptiveGlobalRange mixes nested radius/order/rank/depth energy charts
with smooth gates. Candidate score functions predict normalized E, F,
response and many-body coefficient errors. Group calibration provides a
conformal margin; too few groups cause final-chart selection. Audits
compare the actual mixed E/F and caller-provided actual response and
coefficient diagnostics against an independent reference. A failed audit
raises rather than switching Hamiltonians discontinuously. Calibration
is not a guarantee for all configurations or an automatic error bound.

## Validation and limitations

The independent small-system oracle enumerates all subsets and tests
compressed contractions and derivatives, including order six. The
scaling benchmark uses synthetic factorized tensors and a dilute line
geometry, not chemical accuracy or dense condensed matter. Periodic orthorhombic global geometry and finite-support image sums are now supported; see [independent global references and periodic tensors](perc_global_reference.md). Ewald and induced-dipole references remain separately available. The environment hook can supply a compatible
additive differentiable baseline, but it must use matching residual
training conventions to avoid double counting.

```bash
PYTHONPATH=benchmarks python -c "from perc_cpu import isolate; isolate(); import pytest; raise SystemExit(pytest.main(['-o','addopts=','-q','tests/test_perc_global_manybody.py']))"
python benchmarks/perc_global_manybody.py --output global-report.json
```

## Independent reference extension

See [quantum many-body datasets, periodic image sums and general TT/Tucker/exact charts](perc_global_reference.md).
