# Unified electronic density field

The EN TensorTrain is the authoritative purification. The electron MPO is
built by doubling its electronic cores and tracing spectator modes. Cell
marginals are all derived from that MPO. The balanced interval tree assumes
a fixed ordered spin-orbital frame. It does not change orbital ordering.

At a leaf the field is the marginal. At each parent the new field is
C = rho_parent - rho_left tensor rho_right. This connected spatial operator
can include coherence of any fermionic order. It is distinct from a
particle-RDM cumulant. Selected one- and two-body complex RDM and cumulant
probes are supplied by electronic_density and share the joint coordinates.

OperatorDNC stores bounded MPO channels per cell. It solves the real
Hilbert-Schmidt Gram system, rounds the normalized residual, audits
Hermiticity, N and optionally twice-Sz commutators, rejects dependent
channels, and admits a channel only if the residual decreases. No complete
historical purifications are stored in this operator-memory path. It is a
deterministic residual controller, not yet a trained neural controller.
The compressed operators themselves are not physical density states.

```python
from tope.quantum.perc.density_field import DensityField, OperatorDNC
field = DensityField((0,1,2,3), 2, spin=(1,-1,1,-1), spin_target=0,
                     probes=((0,1,2,3),),
                     memory=OperatorDNC(max_channels=8,max_bond=32))
sample = field.sample(psi, refine=True, time=0.)
next_sample = field.sample(next_psi, refine=True, time=1.)
prediction = field.temporal.predict(2.)
# Frozen dictionary, differentiable coordinates:
frozen_sample = field.sample(psi)
```

Use double precision and the same device, dtype and orbital gauge over
the trajectory. The field expects fixed-N purification and checks the norm
of (N-N_target)X; optional spin labels check Sz in the same way. Symmetry
audits are numerical and do not implement SU(2) block sparse contractions.

For CCANNFeedback, call report_field(x, field, refine=True, time=t) with
a persistent field instance using the same orbital_sites. Reserve
max_channels * number_of_tree_depths + sum(len(p) for p in field.probes)
additional modal columns after legacy density channels. The bridge
routes each cell's coefficients across its member atoms at that depth,
and places complex probes at their first orbital's atom. It returns the
complete unpooled field packet with all residuals and a single CCANN pass.
The old atlas/report paths remain compatible. Existing trained models
must be adapted to the new inputs.

JointTemporalModes fits one SVD to a bounded rolling window of padded
operator/probe coordinates. Its tail is the window Frobenius error, not
a future-time bound. It resets on dictionary version changes. In refine=True mode a forecast can bypass a new Gram projection only when a fresh contracted residual meets the local tolerance. Failed forecasts fall back to ordinary discovery. The packet reports reused_cells and the difference between the forecast and emitted coefficients. It never substitutes predictions into the physical state. Frozen read mode retains gradients. The window retains coefficient rows, not full states.
This is joint space/channel/time compression, not a general five-axis TT
coefficient solver or orbital gauge transport.

Every ChannelFit reports the actual HS residual after admission including
the cap-limited case. Let a,b be child reconstruction error bounds and c
the connected operator error; the parent's bound is a+b+a*b+c because
the exact child density norms are <= 1. root_error_bound assembles this
quantity inductively for the implicit approximate aggregate, up to
roundoff. For a supplied observable O this bounds absolute expectation
error by ||O||_HS times the root bound. The aggregate is not guaranteed
positive; the exact shared purification supplies all physical observables.
No intensive error or size-independent rank theorem is claimed.

For conservative fixed-chart forces, use conservative_force(R,
state_builder, hamiltonian_builder, nuclear_energy). The Hamiltonian
builder supplies live Hermitian ProductTerms rather than the detached
static EN Hamiltonian. The routine differentiates the normalized exact
expectation plus nuclear energy through both the Hamiltonian and the
supplied state builder. Refine operator memory outside the force evaluation.
For a stationary variational state fixed-state derivatives can be used
in a fixed basis. Moving orbital frames, Pulay response, self-consistent
optimization and production MD integration remain separate requirements.

The new workflow exercises purification and spatial consistency, rank and
charge rejection, higher-order phase discrimination, temporal SVD and
prediction, CCANN routing, frozen coordinates and finite-difference forces.
It also runs the prior electronic-density and gyro memory tests.

Complexity depends on purification and channel MPO bonds and dictionary
conditioning. Even with bounded channels per cell, root-span operators
and the exact one-particle RDM can cost superlinear work/storage. The
rank cap is enforced by rejection; achieving the required error uniformly
over molecular size remains a research objective. No GPU or molecular
performance is asserted.
