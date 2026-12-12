# Observable-adaptive conservative PERC

## Design

ObservablePERC is a new shared solver backend, exported by the core PERC
package and available via PERCSolver(method="observable") or auto dispatch
when a trained ObservablePERC is bound. Existing MultimodalPERC/native
reference backends remain compatible. The observable pilot explicitly
enumerates finite atom/fragment cells through order six, with a hard cell
cap; it is NOT a replacement for the scalable hierarchical contraction.

Each observable has independently configurable maximum physical order,
CP channel count or TT bond rank, and a smooth geometry-dependent order
gate and prefix rank gate for EACH order. Channels: energy, scalar
force correction, equal-time longitudinal spin cumulants, and four
directional electric response orders. CP and TT are different
representations: a measured snapshot TT rank is not a CP channel count.
General symmetric TT cells use subset DP to average distinct site-slot
assignments with masks on internal bonds; no permutation enumeration
in the contraction. Order gates multiply the scalar term once.

The energy is one scalar E(R,t)=E0(R)+Eforce(R)+Espin(R)+sum_j c_j(R,d)t^j
with t=F/0.02 atomic units in the benchmark. Forces are negative coordinate
derivatives of this scalar including gate derivatives. Eforce is a scalar
residual, not a separately predicted vector force. Spin cumulant supervision
is an auxiliary equal-time observable, with a learnable scalar energy
coupling; it is not equated with magnetic susceptibility. Directional
electric response coefficients are derivatives of the same scalar along
a fixed direction (d^jE/dF^j=j!*c_j/Fscale^j). The directional model is
not a general Cartesian susceptibility tensor. Periodic absolute E/F
uses a smooth torus metric and training-only composition offsets;
periodic field response is explicitly rejected until a polarization
convention is defined. No guarantee of N-representability for spin outputs.

## Train and reproduce

```bash
python benchmarks/perc_reference_manifest.py --manifest benchmarks/data/perc_physical_reference_manifest.json --output aux.jsonl --failures failures.json
python benchmarks/perc_physical_rank.py --output physical-rank.json --jets-output cp-jets.jsonl
python benchmarks/perc_observable_transfer.py --frames 3 --epochs 35 --hybrid-tt --manifest-data aux.jsonl --cp-jets cp-jets.jsonl --output transfer.json --data transfer-data.jsonl --checkpoint observable.pt
```

The independent FCI/STO-3G H4/H6 generator computes full configuration
interaction energy relative to isolated H, fully re-solved finite-difference
forces, connected spin occupation cumulants in the Lowdin orbital basis,
and a five-point directional electric-field polynomial. The latter is a
finite-field approximation to Taylor coefficients; field-step convergence
and full direction coverage remain necessary. The same configurations carry
all four target types. Train linear and zigzag families, validation bent
families, test dimerized families. Auxiliary counterpoise, MP2/CCSD(T),
CASSCF/NEVPT2 and periodic PBE labels are loaded with explicit reference
contexts. Incompatible unseen contexts are excluded and listed, not
evaluated with randomly initialized reference embeddings. Fragment order
and atom order are distinguished by site mapping. DMRG data not included:
previous external reference jobs failed.

Missing labels are masked. Loss uses normalized observable residuals and
separate coefficient-energy and coefficient-force supervision. Checkpoint
selection minimizes worst normalized validation RMSE. Per-order spin
tolerances can override the generic spin tolerance. Validation-only greedy
cap search tests the full coupled E/F/spin/response model after each cap
change. Passing metrics must remain within budget; failing metrics cannot
worsen. This is exploratory compression when the full chart already fails,
not certification. Test is never used to select caps. Joint test metrics
are also reported exclusively on configurations with all target types,
and strict family metrics expose heterogeneous error.

Calibration interface accepts independently calibrated family-level
predicted errors; simultaneous one-sided margins use Bonferroni allocation.
Insufficient calibration groups produce infinity. It is an optional
interface, not a trained uncertainty estimator or evidence of calibrated
coverage in the small pilot. Fixed chart selection occurs BEFORE dynamics;
an audit failure raises or chooses an independent reference before starting
a trajectory, not an abrupt Hamiltonian switch during MD.

## Completed pilots

Run 48913847339: 16 FCI geometries, regenerated 16/16 auxiliary corpus,
fixed versus adaptive CP, 25 epochs. Aggregate held-out metrics:

| metric | fixed | adaptive |
|---|---:|---:|
| E RMSE eV/atom | 0.679255 | 0.253639 |
| F RMSE eV/A | 2.803588 | 1.766655 |
| spin2 RMSE | 0.085226 | 0.084522 |
| quadratic response coefficient RMSE eV | 0.110773 | 0.012921 |
| quartic response coefficient RMSE eV | 0.039131 | 0.002773 |

Neither passed joint tolerances (E .03 eV/atom, F .1 eV/A, spin .005,
response .001 eV). Exploratory cap vector: E (6,8), force (6,8),
spin (2,16), response1 (2,1), response2 (5,8), response3 (2,1),
response4 (4,1). Low spin order reflects small absolute higher-order
labels in this pilot and should not be generalized to strongly correlated
systems.

Run 48913991687: spin-energy coupling and train-only absolute offsets.
Fixed/adaptive E RMSE 0.823551/0.220471; force RMSE 2.024295/1.755365;
spin2 0.098811/0.094581; quadratic .063775/.035935; quartic
.079543/.002921. Adaptive spin5 and spin6 failed. No simultaneous
accuracy claim. Latest hybrid TT implementation is a subsequent revision.

## Use

```python
from tope.quantum.perc import ObservablePERC, PERCSolver, load_observable_checkpoint

model = ObservablePERC(
    contexts=("fci-sto3g-isolated-H",),
    representations={"spin": "tt", "response2": "tt", "response4": "tt"}
).double()
# For a trained checkpoint:
# model = load_observable_checkpoint("hybrid_tt-observable.pt")
E, F, d = model.energy_forces(z, R, groups, context="fci-sto3g-isolated-H")
# d["gates"], d["spin"], d["response"], d["coefficients"]
# Bind only after reviewing held-out accuracy and reference convention.
# solver = PERCSolver(model, reference="declared reference", trained=True)
```

Remaining: larger chemically diverse all-observable datasets with verified
higher correlation methods, converged force/field labels, multiple field
directions, independent calibration groups and actual TT/CP runtime
scaling measurements. Current gate activity is a compute proxy; fixed
shapes and explicit cell loops mean no guaranteed FLOP savings.
