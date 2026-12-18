# Water and active-space restarts

Use a fresh model per isolated water trajectory. Positions are CPU float64
angstroms, energies eV and forces eV/angstrom.

```python
import torch
from tope.quantum.perc.water import water_model

model = water_model()
z = torch.tensor([8, 1, 1])
x = torch.tensor([[0.,0,0],[.99,0,0],[-.19,.97,0]], dtype=torch.double)
e, f = model.evaluate(z, x)
```

The fit has a frozen seeded AngularCCANN feature extractor, fitted final
linear layer and symmetric fourth-degree internal-coordinate polynomial.
Training uses the first 36 rows of labels.jsonl, with the last 12 held out.
Targets come from direct diagonalization of the two-electron alpha/beta
Hamiltonian in the RHF HOMO/LUMO space with other occupied orbitals frozen.
The reference is STO-3G CASCI, not orbital-optimized CASSCF. The local
sample spans OH lengths 0.92–1.06 angstrom and angles 1.60–1.92 radians.
Held-out energy MAE was 0.103 meV per molecule. Internal derivative MAEs
were 0.00966 and 0.00852 eV/angstrom and 0.00178 eV/radian.
The eighth-power domain score switches smoothly to ActiveDMRG.
It is a geometric heuristic, not a calibrated uncertainty interval.

ActiveDMRG accepts neutral closed shells within the built-in H–Ne basis
and AO limit, subject to SCF convergence and isolated active boundaries.
pairs=k selects 2k electrons in 2k frontier orbitals. The cache stores
right-canonical spatial tensors and bond charges and seeds local Lanczos.
A cold restart occurs every 20 evaluations, after large displacements or
species changes, or following failed sweep convergence. This does not prove
ground-state tracking. Orbital reordering, crossings and degeneracies remain
limitations. Warm starts still reoptimize every displacement.

## Replay from repository root

Build the optional C++ backend for labels and verification.

```sh
python -c 'from tope.quantum.perc.native.gaussian import build; build()'
PYTHONPATH=. python benchmarks/perc_water/labels.py > /tmp/water-replay.jsonl
PYTHONPATH=. python benchmarks/perc_water/fit.py
PYTHONPATH=. python benchmarks/perc_water/verify.py
python -m pytest tests/test_active_mlip.py
```

The fit script reads the checked-in labels and prints the checkpoint.
On one CPU run, 1000 isolated water steps at 0.1 fs took 3.96 s with
9.19e-7 eV peak-to-peak total energy variation and no reference calls.
A separate 12-step trajectory starting in the switching region gave
7.83e-5 eV variation, 111 warm and 6 cold solves. The blended Cartesian
force matched a finite difference within 4e-8 eV/angstrom.
Cold and warm water forces agreed within 2e-6 eV/angstrom. Timings varied
and do not establish acceleration. Hydrogen chain checks at 6, 10 and 14
atoms kept the active space fixed at (2,2). A four-site interacting model
tests multisite restarts separately.

These short tests do not establish production stability, dissociation,
intermolecular interactions, periodic dynamics or transfer to other molecules.
