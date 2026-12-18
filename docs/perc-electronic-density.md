# Sharing electronic density in PERC

For a joint TensorTrain with four spin orbitals followed by a nuclear mode,
configure the existing CCANNFeedback constructor with orbital_sites=(0,1,2,3)
and orbital_atoms=(0,0,1,1). Use modal_width >= 5. Reserve columns 0 through
4 unless additive mixing with legacy channels is intended.

```python
report, modal, density = feedback.report_with_density(psi)
memory = ReferenceDiscovery(5 * len(density.gamma), dimension)
energy, state, residual, discovered = memory.solve(density, apply_h, discover)
```

Keep memory across steps within one basis, orbital ordering and symmetry
sector. Use the incoming predictor state for addressing. The retrieved
reference still needs the solver's residual and state-selection checks.
Use a fresh dictionary when switching from legacy keys.

For differentiable extraction outside the no-grad feedback loop, call
electronic_density(psi, orbital_sites) from the electronic_density module.
Use normalized orthonormal occupation bases and include every fermionic
site, even unoccupied ones. The function normalizes the state internally.
It does not project onto a particle-number sector.

CCANN sums the five orbital features per atom. ReferenceDiscovery flattens
them in orbital order and scales by 1/(1+norm) before addressing GyroMemory.
Different states can share these descriptors. For example, opposite phases
between disjoint determinant pairs can change Gamma without changing the
key. Use the returned complex tensors directly for phase-sensitive observables.
The dense two-particle tensor costs O(M^4) storage. Only the first two
cumulant orders are included.
