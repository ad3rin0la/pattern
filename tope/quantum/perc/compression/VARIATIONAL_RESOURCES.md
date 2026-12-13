# PERC observable-preserving variational resource search

Offline reference implementation. `variational_resources.py` adds variational
MPS fitting, exact additive charge masks, joint finite chart/rank/precision
search, audited order-dependent operators, per-observable contraction precision,
a group-calibrated ridge ranking predictor, and differentiable scalar-energy
blending. The existing `observable_resources.py` is included for standalone use.

## Reproduce
From the parent of the `perc_variational` directory:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q perc_variational/test_variational.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m perc_variational.quick_benchmarks --output benchmark_results.json
```

Requires Python 3.10+, PyTorch, NumPy, SciPy, pytest. The fast molecular/model
benchmark uses dense reference construction only for four spin modes, and MPS/MPO
contractions for selection. The general fitter does not form a dense state.
The longer `molecular_benchmark.py` sector-chart sweep timed out after two
geometries; `quick_benchmarks.py` completed four H2 and three Hubbard cases.

## Usage in PERC

```python
from tope.quantum.perc.compression import (
    Chart, Target, ChargeLayout, path_layout, target_values, fit_cores,
    search_resources, order_charts, contract_fit, ResourcePredictor,
    conservative_energy,
)
# reference_mps: sequence of (left,physical,right) cores.
# full_mpos: name -> compatible PERC MPO or sequence of MPO cores.
targets = target_values(reference_mps, full_mpos, tolerances)
chart = Chart('reference', reference_mps, full_mpos, positions,
              cells=interaction_cells, interaction_order=2,
              correlation=mutual_information)
# Each chart uses the same observable semantics, units and reference targets;
# supply transformed fermionic MPOs when changing orbital order.
charts, targets = order_charts(chart, {1: first_order_mpos, 2: full_mpos}, targets)
best, trials = search_resources(charts, targets, rank_caps=(1,2,4,8),
                               precisions=('float32','float64'))
# Find the selected chart by name, then execute exactly the audited operators.
values = contract_fit(best, next(c.operators for c in charts if c.name==best.chart))
```

Costs: unnormalized distance-weighted log ranks, hyperedge mean-width-weighted
separator log ranks, caller-supplied correlation-weighted separator ranks,
core bytes, and a precision-weighted naive contraction work proxy. Weights
must be calibrated in common units. Full order-audit MPOs are excluded from
online work; search overhead, MPO storage and actual hardware timing are not
included. Finite candidate and local LBFGS search do not certify global minima.

Exact integer additive charges are enforced when a ChargeLayout is supplied;
without a layout even particle-number purity is only audited. S^2 purity uses
a caller-supplied positive squared residual MPO, not exact SU(2) block algebra.
Rank caps for charge layouts require supplied compatible layouts. `path_layout`
merges identical charges and is not a complete multiplicity generator.

`order_charts` accepts genuine caller-built truncated MPO expansions, auditing
both truncated and full operators against the same targets. It does not generate
CCANN expansions, arbitrary tensor graphs, or perform fermionic mode swaps.
`contract_fit` is valid only at the audited geometry/operators. It uses tested
32-bit contractions where tolerated, otherwise 64-bit; cores may be stored in
32-bit independently. All acceptance includes an independent 64-bit audit.

`conservative_energy` differentiates a smooth blend of fixed differentiable
energy charts; no discontinuous rank selection in production dynamics. It is
not a molecular-dynamics validation and does not guarantee blended accuracy.

## Validation

Seven standalone tests pass: variational recovery, exact charge masks,
precision selection and execution, conservative derivatives, predictor calibration,
infeasible constraints, and interaction-order audit. Bell-state rank-one
observable error fell from 1 to 2.98e-10. The finite-difference force check
agreed within 4.11e-10 in the synthetic potential.

Four H2/STO-3G full-CI cases with bond distances 1.4, 2.5, 4, 6 bohr and three
exact two-site Hubbard cases U/t=2,8,20 completed 40 candidates each. Results
in benchmark_results.json. H2 at 1.4 bohr and all Hubbard cases select ranks
(2,2,2), 96 bytes versus reference (2,4,2), 320 bytes. Other H2 cases select
(2,4,2), 160 bytes. 28 of 39 chosen observable contractions use FP32. H2
maximum energy error 1.10e-7 Ha; force error 1.35e-8 Ha/bohr; spin error
1.65e-8. These are errors against finite-basis references, not chemical accuracy.
The H2 force is the derivative of the full Hamiltonian in the consistently
orthogonalized AO basis at fixed geometry, approximated by finite differences.

Predictor: trained on three H2 geometries, calibrated on fourth, tested on 120
Hubbard candidates. Empirical upper coverage 100%, but predicted zero feasible
candidates out of 12 actually feasible: overconservative, no demonstrated useful
transfer. It remains a prioritization-only experimental component.

## Remaining work

No actual transition-metal reference dataset was available; PySCF is absent
and network package installation is unavailable. Hubbard is a model stress
test, not a transition-metal molecule. Real Fe-S/FeH active-space references,
SU(2) tensors, automatic graph and CCANN order construction, molecular dynamics,
and chemical-family-general predictor training remain outstanding. Full Pattern
repository CI was not run in this standalone environment. No general spectral
price evaluation or end-to-end speedup is claimed.
