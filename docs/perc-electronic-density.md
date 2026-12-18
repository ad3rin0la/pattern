# Matrix-free electronic density feedback

Use one fixed, orthonormal spin-orbital frame and occupation ordering per
dictionary. Supply all electronic sites in train order. Nuclear modes are
spectators. Keep the train immutable while using the density object.

For four orbitals on two atoms, pass these keyword arguments to CCANNFeedback
with modal_width=11. Reserve all eleven columns for density input.

```python
options = dict(orbital_sites=(0,1,2,3), orbital_atoms=(0,0,1,1),
               density_probes=((0,1), (0,1,2,3)))
# Supply **options to CCANNFeedback at construction.
memory = ReferenceDiscovery(26, dimension)
report, modal, density = feedback.report_with_density(psi)
energy, state, residual, discovered = memory.solve(density, apply_h, discover)
```

A two-index probe adds Re and Im of gamma. A four-index probe adds Re and Im
of Gamma followed by Re and Im of its connected cumulant. Each probe has
dedicated columns on the first index's atom. For total probe width P use
5+P modal columns and 5*M+P memory inputs. Keep the probe order fixed.
The DNC rescales the entire key by 1/(1+norm) before addressing.
Rebuild dictionaries and retrain models using old five-channel descriptors.

The first five channels are population and complex one- and two-body
projections, summed by atom. With probes, the pair projection uses selected
connected entries. Without probes, it sweeps independent pair entries,
weighting Gamma plus its cumulant. Projections can collide. Explicit probes
retain selected relative phases before learned processing, subject to floating
point precision. They do not make retrieval unique. Align orbital gauges
between geometries and retain independent solver acceptance checks.

Use electronic_density(psi, sites, probes=...) outside no-grad feedback for
autograd. Call density.element(p,q,r,s, connected=True) for a single cumulant,
or iterate density.entries() for independent complex entries of both tensors.
Only explicit .Gamma and .cumulant exports allocate dense fourth-order tensors.
Inference stores gamma, the state, temporary train contractions and probe
outputs. Without probes, the sweep still takes O(M^4) overlaps. With probes
it takes O(M^2 + P) overlaps including gamma. Each overlap also depends on
train length and bond dimensions. Autograd can retain intermediates for the
whole sweep, so prefer selected probes for training. Keep P bounded to avoid
large memory controllers and wide modal layers.
