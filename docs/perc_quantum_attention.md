# PERC Adaptive Quantum Attention Engine

This experimental controller separates the differentiable physical potential from electronic work scheduling. No molecular weights are shipped. Existing distance-only policies remain the default.

## Fit and evaluate

Use a fixed, complete partition. Group zero is the sorted QM core. Subsequent groups are the promotable fragments in policy order. Combine fragments that must move together before construction. Supply both directions of an edge for reciprocal messages. Include core contacts and candidate reactive contacts, since an absent edge transmits no distance information. Use coordinate-independent scalar features and a fixed graph along each trajectory.

```python
from tope.quantum.perc.quantum_attention import QuantumAttention
import torch

model = QuantumAttention(features, edges, groups, ccann=True).to(R)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for coordinates, target in training:
    optimizer.zero_grad()
    loss = (model(coordinates) - target).square().mean()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    predictions = torch.stack([model(x) for x in held_out_coordinates])
    model.calibrate(predictions, held_out_targets, alpha=0.1)
model.requires_grad_(False)
policy = solver.adaptive_qmmm(z, core=groups[0], fragments=groups[1:],
                              attention=model, **chart_options)
result = policy.evaluate(R)
```

Supply the existing chart options including anchor and valid distance bounds (validated but unused for learned gates), fragment charges, atomic MM charges, MM residual, independent reference and energy and force tolerances. Use float64 for native verification. Never use inference mode for the gate gradient. Keep features, graph, model and calibration frozen during integration. Recalibrate after any change.

For labels use discrepancy_targets with candidate omission energies [G], monitored forces [G,N,3], a common high-level reference and weighted action columns [G,D,K] with orthonormal transported frames [G,D,r]. G excludes the core. Normalize by positive energy, force and electronic tolerances. The third output measures unresolved Frobenius weight. It need not equal a wavefunction error. Train with independent molecular systems and separate trajectory families for calibration and evaluation.

The one-sided split conformal margin uses the maximum underprediction over fragments and outputs per held-out system. Its marginal coverage requires exchangeability. It gives no uniform guarantee over an adaptive trajectory. The smooth maximum drives a quintic gate over 0.75–1.25. Force evaluation includes weight derivatives. Each learned evaluation audits energy and force against the supplied reference and raises on failure. This costs a reference calculation per step. The separate electronic residual check belongs in renew.

## Partitions and charge

connected_fragments keeps all supplied bonds except explicitly approved single-bond cuts. It cannot perceive resonance or assign valence. Supply chemically reviewed cuts, atom charges, and cooperative pairs. For each chart, boundaries(qm) must return all crossing links oriented from QM to MM as (qm_atom, mm_atom, fraction, redistribution_recipients). The link chart redistributes charge and pulls forces back. The caller supplies bond corrections, consistent energy zeros and double-counting corrections. Only closed-shell charts are supported. Default maximum is five switching groups (32 partitions). The fragment Transformer is dense over groups.

## Electronic scheduling

Use allocate for separable estimates only. For coupled decisions use select_joint_plan with integer level rows, whole-system normalized error triples and cost triples for resolution, correlation and renewal. This minimizes the sum over the supplied feasible plans. Cost components must use common units. No level-specific accuracy ordering is assumed.

Pass selected levels to renew in compatible sector, dimension and gauge buckets. Provide Transformer query keys [B,d], memory keys [M,d], stored states [M,D], nonnegative temporal links [M,M] and transport [B,D,D]. The content read and one forward temporal read are warm starts. The caller maintains the memory bank and links. Supply residual(states, levels) returning one norm per row and a mapping keyed by LEVELS to batched solver callbacks (indices, guesses). Check sector, normalization and desired root in the residual, since a small eigen-residual alone does not select a ground state. Failed rows are recomputed and rechecked. Never use history to switch the physical potential.

Scheduling tensors stay on their input device. Dynamic indexing and failure checks can synchronize. Native QM/MM charts still run RHF. DFT, correlated and geometric DMRG renewal require application-specific solver callbacks. No end-to-end GPU speedup or bounded renewal rank is established.

## Validation

Run with the project dependencies installed.

```sh
python -m pytest -q tests/test_perc_quantum_attention.py tests/test_perc_topology_development.py tests/test_perc_smooth_resolution.py
python -m benchmarks.perc_quantum_attention
```

The H4 case verifies a force component against energy differences using a constructed transition and loose audit limits. The reduced-unit double well fits synthetic labels and checks Verlet convergence. Neither validates reaction barriers, coverage on unseen chemistry or production savings.
