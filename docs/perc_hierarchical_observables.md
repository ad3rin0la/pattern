# Hierarchical observable-adaptive electronic residuals

This extends the shared ObservablePERC backend. Existing explicit CP/TT
models and native/external electronic reference solvers remain available.
The new class is an ObservablePERC subclass and can be bound to PERCSolver
with method="observable" (or auto dispatch) after independent validation.

## Seven improvements

1. **Multireference spin tensor supervision.** Independent FCI in a fixed
   Löwdin spatial orbital frame generates connected longitudinal
   correlations through six sites and full two- and four-site Cartesian
   spin tensors. Spin operators act on the determinant wavefunction with
   fermionic signs. The current training generator uses closed-shell
   singlet H4/H6 systems across eight geometric families. The model
   enforces zero odd spin cumulants for these time-reversal-invariant
   singlets. Its even-order tensor model uses the invariant delta-pairing
   basis, including learned signed fourth-order components whose sum
   preserves the independently supervised longitudinal cumulant. This is
   not an arbitrary open-shell, spin-orbit or N-representable RDM model.
2. **Electronic residual.** Matched absolute-energy RHF reference is
   subtracted from FCI and MP2 E/F labels and Cartesian field tensors
   where available. The high chart learns FCI residuals above a learned
   MP2 residual chart; the external RHF scalar is added at inference.
   Baseline force at zero field uses the analytic RHF gradient;
   nonzero-field derivatives use re-solved finite differences.
   The external baseline callback provides first derivatives only.
3. **Full Cartesian response.** E(R,f)=E0(R)+sum_j T_j(R):f^j,
   j=1..4, f=F/Fscale. Symmetric Cartesian tensors are built from
   geometry-covariant vectors, second moments and identity tensors,
   using rank-weighted contractions. Energy derivatives equal
   j!*T_j/Fscale^j. Finite-field labels fit 35 total polynomial
   coefficients from 61 fields, record conditioning and fit residual,
   and require field-step convergence for definitive derivative accuracy.
   Directional-only old model remains available. The external RHF
   physical response is reconstructed by independently fitting the
   baseline and adding its tensors. Periodic field response is not
   supported by this molecular backend.
4. **Active learning.** Two independently initialized models predict
   each observable; normalized disagreement ranks unlabeled candidates.
   The actual reference oracle calculates selected FCI/MP2/RHF labels,
   appends only training-family records and optionally refits the
   ensemble. Test/validation/calibration families cannot enter the pool.
   The predeclared acquisition/refit experiment does not use test errors
   to choose records. Oracle failures are recorded.
5. **Hierarchy.** Each distinct-site subset has one owner. Elementary
   symmetric polynomial contractions sum all CP-factorized coefficients
   through order six without N^k enumeration. Spatial gates blend fine
   site factors with leaf-pooled factors; fixed owner-dependent readouts.
   Queried spin cells are evaluated individually using the same
   contraction, indexed by owner. No dense pair matrix is formed, and
   neighbor geometry uses a smooth sparse cutoff. This is a symmetric CP
   representation, not a general hierarchical TT algorithm. Fixed
   tree topology is required in dynamics.
6. **Independent uncertainty.** Family-held-out train, validation,
   calibration and test splits. Ensemble disagreement is calibrated
   separately for each observable by maximum family residual and
   simultaneous Bonferroni margins. Too few independent families
   produce infinite bounds. The small H-only pilot cannot certify
   chemical-family transferability. External datasets may supply
   consistent contexts and additional independent families.
7. **Joint resolution.** Each observable, fidelity and owner has
   per-order smooth order, prefix rank, spatial and high-fidelity
   correction gates. All are optimized jointly under normalized E/F,
   spin and Cartesian response losses and a channel-activity penalty.
   They enter the same scalar and are differentiated for forces.
   Both fine/coarse paths are evaluated, so activity is not a
   demonstrated reduction in actual FLOPs or electronic solver cost.

## Reproduce

```bash
python benchmarks/perc_hierarchical_transfer.py --frames 2 --epochs 8 --active-round --output hierarchical-report.json --data hierarchical-data.jsonl --checkpoint hierarchical.pt
python benchmarks/perc_hierarchical_scaling.py --output scaling.json
```

The first command requests 32 independent geometries (64 low/high
residual records), with two additional active-learning geometries
if the oracle succeeds. FCI nuclear forces are finite differences
(0.003 angstrom); RHF/MP2 zero-field forces are analytic. Normalized
field scale is 0.02 atomic units. Four independent splits by geometry
family and size: linear/zigzag/ring train, bent validation, ladder/arc
calibration, dimerized/twisted test. This is broader geometry coverage,
not a chemically diverse production dataset. The report compares
baseline-only RHF with learned delta on identical held-out FCI examples
and reports aggregate, per-family, simultaneous high-fidelity, spin
tensor and Cartesian metrics, gate statistics, calibration and acquired
records. Existing improved CCSD(T)/NEVPT2 and periodic datasets are
not automatically combined with these labels; a matched baseline and
consistent orbital/fragment mapping must be provided. Prior external
DMRG-SCF/NEVPT2 jobs failed and are not substituted with FCI.

## Example

```python
from tope.quantum.perc import (
    GlobalComplex, HierarchicalObservablePERC, RHFBaseline, PERCSolver,
    physical_cartesian_response
)
# Configure/restore trained checkpoint with its exact metadata first.
hierarchy = GlobalComplex.from_groups(leaf_groups, len(groups))
baseline = RHFBaseline(z, basis="sto-3g", field_scale=.02)
E,F,d = model.energy_forces(
    z, R, groups, context="RHF-delta-STO3G", hierarchy=hierarchy,
    fidelity="high", baseline=baseline, field_vector=R.new_zeros(3),
    spin_queries=[(0,1)]
)
# d["cartesian"] contains RESIDUAL tensors, not the full RHF+delta response.
full_tensors, field_fit = physical_cartesian_response(d["cartesian"], baseline, R)
```

Here the model must have a matching absolute molecular reference
convention. Do not add an RHF baseline to an unrelated total-energy
checkpoint. For fixed hierarchy trajectories the entire scalar is
conservative up to numerical baseline derivative error; do not change
charts or hierarchy abruptly. Electronic-field response is not valid
for periodic boundary conditions or strong-field ionization.

## Validation

The earlier observable hybrid TT benchmark (run 48914549616) completed:
adaptive CP was better for energy and force, hybrid TT for sixth-order
spin and quartic response; none met all physical tolerances.
The new workflow tests full spin references, fourth-order Cartesian
derivatives, rotation/force covariance, exact coefficient coverage
and RHF gradients, and benchmarks end-to-end learned hierarchical
energy/force scaling. Its independent quantum training and active
oracle are a separate job. Check the latest workflow outcome rather
than assuming new models meet tolerances.

Known remaining scientific risks: converged basis/field/coordinate
derivatives, larger and chemically diverse multireference data,
independent chemical calibration populations, non-singlet tensor
supervision, periodic electric polarization, actual runtime adaptive
kernel pruning, and a general hierarchical TT representation.
