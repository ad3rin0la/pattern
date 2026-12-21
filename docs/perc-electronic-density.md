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
connected entries. Without probes, the pair channel projects Gamma plus its cumulant
against a decomposable pair u wedge v, with u_i=(i+1)/M and v_i=u_i^2.
Two bond-two annihilation operators form the shared ket. One overlap per
independent bra pair gives the projection before pooling. This covers
all ket pairs but does not reconstruct the two-particle matrix.

## Distinguishing states beyond two-body information

Use electronic_distance2(x, y, orbital_sites) to compare arbitrary joint
TensorTrains on the same chart. It computes the squared Hilbert-Schmidt
distance between normalized electronic density operators. Zero means equal
electronic density operators in exact arithmetic. Pure electronic states
use normalized overlaps. Spectator modes require two-copy swap contractions
with up to fourth-power bond dimension storage for the environment.
Roundoff near zero limits discrimination. Align orbital frames first.

ReferenceDiscovery stores a detached CPU snapshot of each accepted input
train alongside the associated solver reference, including in state_dict.
For density inputs it compares every occupied anchor and orders retrieval
by electronic distance. Learned weights set softmax sharpness. Use a fresh
density-only bank. Cost grows with occupied slots and train sizes. Different
queries can have equal distances to stored anchors. Solver acceptance and
independent ground-state checks remain necessary.

For CCANN pass density_anchors=(reference_train,) to append one global
distance column to each atom after the probe columns. Increase modal_width
by the number of anchors. DNC input width is unchanged. Keep anchors fixed
and immutable. Including every member of a finite reference set separates
its distinct electronic densities. A fixed finite feature map has no such
guarantee for arbitrary unseen states. Compare two trains directly when
testing equality.

Call electronic_density(psi, sites, probes=...) outside no-grad feedback
for autograd. Use density.element(p,q,r,s, connected=True) for a single
cumulant. Feedback uses O(M^2 + P) overlaps for P probe columns, plus
anchor comparisons. Each overlap depends on train length and bond sizes.
Only explicit entries() enumeration and dense Gamma or cumulant exports
require quartic output work. Training may retain contraction intermediates.
Rebuild old dictionaries and recalibrate models for the changed projection.

## Adaptive comparisons and arbitrary pair contractions

For inference, reserve one additional unused final modal column and keep
one ElectronicAtlas from electronic_density per fixed orbital frame.

```python
atlas = ElectronicAtlas(orbital_sites, tolerance2=1e-10)
slot, distances, reports, density = feedback.report_adaptive(psi, atlas)
result = density.pair_action(weights)
connected = density.factor_action(left, right, connected=True)
```

report_adaptive is an opt-in alternative to report. It adds an immutable
snapshot when every squared distance exceeds tolerance2, then runs the
model once per stored reference. Keep the ordered distances with the model
outputs. A learned model may ignore a column. Each stored density has a
unique zero in its own row in exact arithmetic. With zero tolerance and
exact comparisons every new distinct density is admitted. In floating point
choose a threshold appropriate to precision and conditioning. Nearby states
can share a slot. Recompute old rows against the same atlas version before
comparison. Storage and model calls grow linearly with reference count.
The atlas is separate from bounded DNC memory.

pair_action computes Y[p,q] = sum over r<s of Gamma[p,q,r,s] weights[r,s].
The output is skew symmetric. Set connected=True to substitute lambda.
factor_action uses weights = left.T @ right - right.T @ left for K by M
factors, with ordinary transpose. The algorithm uses K times M choose 2
train overlaps. General weights use M-1 factors and cubic overlap count.
Each overlap traverses the train, so cubic overlap count does not imply
cubic runtime. Reconstructing every matrix entry still has quartic output
size. No truncation is performed.
