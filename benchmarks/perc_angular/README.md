# Angular CCANN transfer experiment

From the repository root with float64 CPU positions in angstrom and long atomic numbers

```python
from tope.quantum.perc.angular import load_angular
from tope.quantum.perc.mlip import PERCMLIP
model = load_angular("benchmarks/perc_angular")
engine = PERCMLIP(model)
energy, forces, energy_radius, max_force_radius = model.interval(z, positions)
```

Use neutral H/He systems only. Two passes share learned bond affinities, capacity normalization, first and second Legendre angular moments, zero-sum charge transfer and spin messages summing to electron parity before propagation. Electronic features are latent, without charge or spin density labels. The three independently initialized members fit the same energies and Cartesian forces from minimal-basis full CI in the smallest absolute spin projection sector. Forces use a central difference step of 0.0001 angstrom and translation symmetry. Model forces differentiate the energy.

To reproduce in this directory

```sh
export PYTHONPATH="../..:$PYTHONPATH"
python angular_data.py > angular.jsonl
python fit_angular.py
python calibrate.py > metrics.json
python transfer_angular.py
```

Separate RNG streams generate 268 fit, 100 calibration and 100 test records. Each family has 20 calibration and 20 test draws. The 19th ordered joint score sets the nominal 90% split conformal radius. Scores maximize standardized per-atom energy and maximum component force errors. Radii returned in eV and eV/angstrom apply jointly under exchangeability with the corresponding family. Composition lookup alone cannot check geometry distribution. Never assume coverage for trajectories, novel compositions or arbitrary angles. No automatic electronic fallback.

Metrics use per-geometry per-atom energy and Cartesian component MAE. Joint test coverage was 91/100. On ten unseen H2He geometries errors were 0.224 eV/atom and 0.978 eV/angstrom. The old bent H3 challenge reached 0.0314 and 4.824, and wide H4 reached 0.00736 and 0.167. This opt-in experimental model fails the production accuracy criteria.
