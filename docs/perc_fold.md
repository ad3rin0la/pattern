# PERC-Fold development preview

Use with a trained, independently validated PERCMLIP-compatible potential.
Provide one anchor index per residue in sequence order for one chain, typically
C-alpha. All arrays must use the same atom order. The anchor radius is
unweighted. Distances are in angstrom, time in fs, masses in amu and energies in eV.

```python
from tope.quantum.perc.folding import ContactMap, PERCFold

contacts = ContactMap.build(native_xyz, ca_indices, cutoff=8., gap=3)
engine = PERCFold(model, contacts)
for frame in engine.sample(z, xyz, velocities, masses, dt=0.1, steps=100):
    print(frame.energy.item(), frame.contact_fraction.item(),
          frame.radius_of_gyration.item())
```

Energy is potential energy. Inherited trajectory() retains the original four
outputs. Default strength zero leaves the base dynamics unchanged. For a guided
experiment, strength in eV multiplies the negative sum of smooth occupancies.
An occupancy is one half at 1.2 times its reference distance, with logistic
slope parameter 5 inverse angstrom. The contact fraction is their mean.
A positive bias strength favors proximity and requires a physical base model
with short-range repulsion. Guided runs cannot demonstrate blind folding or
unbiased kinetics. No periodic wrapping, thermostat or solvent model is added.

## Optional DMRG surface

```python
from tope.quantum.perc.folding import DMRGReference

engine = PERCFold(model, contacts, reference=DMRGReference(problem, surface),
                  score=uncertainty_score)
```

problem(z,r) constructs a dict with source, positions (orbital coordinates),
target, native_kernel, correlation and optional cells in orbital indices.
The adapter forwards these to topology_adaptive_dmrg at each requested geometry.
surface(result,z,r) must reject unconverged results and provide a scalar
full-system energy on the same zero as model and matching negative derivatives
of shape (atoms,3) in eV/angstrom. The caller supplies both functions.
No automatic active-space selection or protein force backend is bundled.
The differentiable invariant score(z,r) selects base at <=0 and reference at
>=1. PERCMLIP differentiates the intermediate switch. Contact fraction alone
does not measure electronic uncertainty.

Run python -m pytest -q tests/test_perc_fold.py. These synthetic controls
exercise Verlet, contact selection, force differentiation and rigid motion
with a substitute solver. A native electronic calculation and protein ensemble
benchmarks remain unverified.
