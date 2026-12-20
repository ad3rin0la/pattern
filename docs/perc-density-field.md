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

## Adaptive orbital, topology, learned and spin-resolved extensions

The following options extend the original fixed-chart path. Refinement is
performed between energy/force evaluations.

### Orbital gauge transport

```python
from tope.quantum.perc import OrbitalLink, transport_orbitals
# overlap = C_reference† S_reference,current C_current
link = OrbitalLink.from_overlap(overlap, tolerance=1e-6)
sample, receipt = field.sample_in_frame(psi_current, link, refine=True, time=t)
out, modal, sample = feedback.report_field(psi_current, field, refine=True,
                                          time=t, frame_link=link)
```

The polar factor of the cross-overlap is second-quantized by adjacent
fermionic Givens rotations. The vacuum, single-occupation and double-
occupation sectors transform respectively by 1, U and det(U).
Binary electronic modes must be contiguous; non-electronic modes remain
spectators. Use spin_scalar for interleaved spin partners. Subspace
singular values must be within tolerance of unity. Changes in active
subspace require rebuilding the chart. No projection onto a different
active-space dimension is performed. TT truncation is audited using
the sum of discarded Frobenius norms scaled by the input state norm.
Both transport and subspace errors are reported separately from the
density-field reconstruction bound. The transport is discrete and is
not differentiated through the force graph.

### Correlation-dependent hierarchy

Choose adaptive_topology=True and optionally max_depth and
topology_hysteresis when constructing DensityField. The interval tree
is selected by a greedy search of all admissible contiguous cuts with
a depth limit. It uses the connected density HS norm weighted by
interval length as a computational cost proxy, with a small imbalance
penalty. The candidate must reduce the measured whole-tree objective.
Unchanged interval/split dictionaries survive topology changes;
obsolete channels are discarded. The temporal coordinate version
changes when topology changes. The maximum CCANN layout is fixed by
field.modal_depth, so the probe offset remains fixed across changes.
The algorithm does not yet reorder orbitals, optimize unrestricted
hypergraphs or guarantee the minimum feasible interface rank.

### Learned DNC scheduling

```python
from tope.quantum.perc import DensityField, OperatorDNC, LearnedRefinement
policy = LearnedRefinement(hidden=16, replay_capacity=256)
field = DensityField(orbital_sites, electrons,
                     memory=OperatorDNC(max_channels=8, max_bond=32),
                     adaptive_topology=True, controller=policy,
                     refinement_budget=4)
optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
packet = field.sample(psi, refine=True)
if policy.replay:
    loss = policy.train_step(optimizer)
```

Each attempted refinement produces a supervised utility target equal
to observed residual decrease divided by newly retained operator
parameter count plus one. This is a work proxy, not measured wall time.
Replay is bounded and contains only feature/utility pairs. The neural
controller learns priorities under a per-sample cap on new channels;
untrained priorities use measured residual magnitude. Actual symmetry,
conditioning, residual and rank audits are independent of the learned
scores. An exhausted budget may yield an unaccepted sample. Training
generalization on molecular trajectories has not been established.

### SU(2)-resolved native tree contractions

```python
result = field.sample_su2(native_su2_model, refine=True, time=t)
out, modal, result = feedback.report_su2_field(native_su2_model, field,
                                               refine=True)
```

The native SU2TreeDMRG reduced intertwiners are expanded locally with
Clebsch–Gordan coefficients. An ordered spatial-orbital tree is converted
to a capped spin-orbital TT using open-boundary subtree trains; no full
configuration vector is formed. The exporter caps local workspace and
rejects excessive rounding. Discovered operators are independently
contracted against native SU(2) tree environments, using an exact
realification for complex MPOs. The result reports the target (N,2S,2M),
TT export error and native-channel discrepancy. The tree remains the
spin-protected authoritative state. This uses existing native real CPU
magnetic environments and reduced parameter blocks; it is not yet a
fully Wigner–Eckart-reduced or GPU-resident MPO kernel. The export
requires ordered contiguous spatial orbitals and has no nuclear branch.

### Moving-frame conservative forces

```python
from tope.quantum.perc import moving_frame_force
energy, forces, C = moving_frame_force(
    R, overlap_builder, state_builder, hamiltonian_builder, nuclear_energy,
    generator_builder=generator_builder)
```

For positive-definite AO overlap S=L L†, the frame is
C=L^{-†} exp(K) for optional anti-Hermitian K. The state and live
Hamiltonian builders receive (R,C). Differentiating the total energy
through the Cholesky orthogonalization and matrix exponential includes
AO metric and frame response as well as differentiable state response.
The builders must supply all geometry-dependent integrals in the graph.
A stationary variational state may instead be treated with the matching
stationarity conditions. The routine does not solve the coupled
orbital-response equations for an arbitrary externally detached state,
and does not perform production QM/MM integration.
