# General multimodal PERC

The core package now exposes a multimodal conservative potential for
molecules and other finite atomistic systems, independent of the
transition-metal development branch. Existing PhysicalCCANN APIs remain
unchanged. This is a new opt-in model, not a rewrite of every native solver
or the separate ToPE protein-classification pipeline.

## Modalities and conservative energy

The encoder uses atom species, charge, spin and smooth local radial
features. Geometry, electronic population, spin, correlation and
polarization features are fused on fixed candidate cells. Electronic
cochains summarize orthonormal AO density blocks using traces, block
norms, cross-block norms and cubic traces. They are invariant to local
orthogonal gauge rotations within a fixed AO-to-atom assignment. These
scalar observables do not replace full orbital tensor equivariance,
2-RDM, entanglement or frequency-dependent response data.

For production, the default encoder predicts electronic modalities
from geometry. Computed electronic observations can supervise auxiliary
heads without making expensive electronic solves an inference requirement.
A caller may provide differentiable electronic features via provider(R).
Detached geometry-dependent features are rejected; the caller must ensure
the provider actually includes the correct response derivatives. No
automatic differentiation through a black-box SCF/DMRG solver is implied.

The model combines composition/state offsets, a PhysicalCCANN geometry
baseline and fidelity-specific additive atomic/cell energy corrections.
Fidelity IDs are user-defined matched references. The higher level sums
all lower correction heads when multifidelity is enabled. Energy and
force labels can be independently missing. Production forces are always
negative coordinate derivatives of the same total scalar energy.

## Tensor coupling

For each cell, a five-core train contracts the geometry, electronic, spin,
correlation and polarization latent vectors. The chain represents
nonadjacent as well as adjacent couplings. A typed cross-modal incidence
layer explicitly adds six separate rank-gated low-rank message maps:
geometry/electronic, electronic/spin, geometry/spin, electronic/correlation,
geometry/polarization and correlation/polarization. These learned maps are
not independently identified physical observables. Their projections are
dense; compact contraction applies to the subsequent TT. Four bond-specific nested smooth
rank gates control the active prefix channels; all gate derivatives enter
the energy gradient. Fixed maximum dimensions allow ordinary training.
Compact inference groups cells with identical exact active prefix ranks
and slices the cores, so inactive channels are not contracted. There is
no SVD-based geometry-dependent gauge change and no hard thresholding
of nonzero gates. Rank gates are basis-dependent learned channels,
not singular-value estimates or guaranteed optimal TT ranks.

Adaptive cell-order gates multiply higher-order residual contributions.
The baseline PhysicalCCANN still evaluates its supplied cell candidates.
The activity loss is a proxy, not end-to-end timing or a certified
acceleration. Fixed candidates are required for smooth chart behavior;
default exhaustive cells are suitable only for small systems.

The physical candidate controller additionally accepts descriptors
(order, operator rank, spatial level, precision bits, fidelity ID, modal
rank) and predicts separate normalized E/F errors. The existing
conservative chart policy includes switching forces. Candidate E/F jets
must share a reference and coordinates, and production candidates must
be fixed smooth energies. Low precision rounding is audit-only. Group
split-conformal calibration falls back to reference when insufficient
groups are available; it is not a universal accuracy proof or a bound
on transition forces.

## Example

```python
import torch
from tope.quantum.perc import MultimodalPERC
z = torch.tensor([8,1,1])
R = torch.tensor([[0.,0.,0.],[.76,0.,.59],[-.76,0.,.59]])
model = MultimodalPERC(width=24, rank=4, order=3,
                      fidelities=("RHF","CASSCF","NEVPT2"))
E,F,diagnostics = model.energy_forces(z,R,fidelity="NEVPT2",compact=True)
# Random weights are NOT a physical prediction: train/load a checkpoint.
```

## Training

JSONL rows contain unique id, group, split (train/validation/test), z,
positions (angstrom), charge, spin, fidelity (matching model names),
reference (common energy-zero convention), energy (eV) and/or forces
(eV/angstrom), optional atom-local modalities. A family may not cross
splits, including different fidelity records. All fidelity targets need
matched Hamiltonian/basis/energy reference conventions. Use absolute or
consistently atom-subtracted energy values, not pointwise shifted jets.

The trainer supports symmetric projection of conflicting E/F gradients
and auxiliary electronic observables. This is a local multiobjective
optimizer; it does not prove global Pareto optimality. Validation selects
checkpoints and test families are not used for selection.

```bash
python benchmarks/perc_multimodal_benchmark.py --isolated --epochs 15 --frames 4 --seeds 0 1 --write-data multimodal.jsonl --output report.json --checkpoint-dir checkpoints
```

The default ablation calculates real RHF/MP2 energies, analytic gradients
and density cochains for nine small organic/inorganic families with
PySCF. It runs geometry, geometry-adaptive, multimodal, multimodal-adaptive,
multifidelity multimodal and full models. It reports held-out E/F and
within-family energy differences, parameter count, label exposure,
gradient conflicts and measured training duration. Equal epochs/seeds
do not imply equal parameter count or update budget: multifidelity uses
additional low-level labels, so attribution of a gain requires further
matched-compute ablations. Optional --data accepts equivalent external
datasets, e.g. multireference DMRG-SCF and NEVPT2 labels. The benchmark
does not generate those expensive labels by default.

## Limits

No transferable fitted model or accuracy improvement is asserted before
the independent benchmark completes. No periodic boundary/environment
force field is automatically supplied by this finite-system model.
Large protein, materials and transition-metal applications require
appropriate datasets, sparse fixed chart neighborhoods, physically
matched long-range baselines, and independent validation. True
orbital-gauge-covariant multimodal tensors and full response kernels
remain separate extensions.
