# PERC tensor field network: primary learned execution

This backend replaces the expensive electronic contraction path for **trained
energy/force inference**, rather than adding a network energy to a full
correlated Coulomb solve. It does not replace the microscopic electronic
Hamiltonian as a physical law, and it is not an ab initio wavefunction solver.
No electron-repulsion integrals, MPOs, determinant vectors, or SCF calls are
constructed during field inference. Native PERC-EN remains an independent
reference and can supply matched energy/force labels or a smooth correction.

## Model

Each atom carries g scalar (0e) and g vector (1o) channels. Symmetric species
embeddings and smooth radial features supply local source fields J and
nonnegative bounded graph couplings w. The latent vector field is equivariant
under orthogonal transformations, including reflection; the scalar energy
is invariant. In eV/angstrom units, the stationary functional is

    E = sum_i atomic(Z_i) + min_F [
        0.5*||F||² - J.F +
        0.5*sum_edges w_ij||F_i-F_j||² +
        sum_i,a lambda_a (sqrt(1+||F_ia||²) - 1)
    ]

F contains scalar and three Cartesian vector components. Because the
stationary field depends jointly on all connected sites, eliminating it
generates nonadditive interactions of arbitrary effective support without
explicit k-site tensors. This is not a measurement of quantum connected
RDMs or a proof of an exponentially decaying molecular cumulant tail.

The graph term is a weighted Hodge 0-Laplacian. With unit local stiffness,
nonnegative weights, and degree cap D, w_ij <= coupling/D, the Hessian of
the field energy lies between I and L I, where L=1+nonlinearity+2*coupling.
The fixed gradient update of step 1/L contracts by <=1-1/L. The norm of the
stationarity residual bounds the distance to the minimizer and half its
square bounds the excess energy, in exact arithmetic. The numerical
certificate concerns the **learned** functional only. It is not a
bound on molecular reference error.

Training and production force evaluation differentiate the same fixed
iteration count, including the geometry-dependent source and graph weights.
This avoids treating an approximate stationary field as exactly stationary.
A C2 compact cutoff in squared distance gives smooth edge insertion and
removal. CPU cell-list topology generation avoids a dense pair table;
bounded bin occupancy is needed for near-linear discovery. If a neighbor
or residual budget is violated the model refuses evaluation rather than
silently clipping neighbors or changing surfaces.

## Use existing reference labels

```python
import torch
from tope.quantum.perc import TensorFieldNetwork, TensorFieldConfig, PERCEN, PERCSolver, PERCMLIP

# eV and angstrom; PERCEN is currently a closed-shell RHF teacher.
# For correlated physics, supply independent consistently referenced
# correlated labels instead of RHF labels.
model = TensorFieldNetwork(TensorFieldConfig()).double()
teacher = PERCEN()
labels = list(teacher.labels(training_geometries))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(epochs):
    for sample in labels:
        optimizer.zero_grad()
        model.loss(sample).backward()
        optimizer.step()

# Only after independent held-out validation of energy AND forces:
solver = PERCSolver(model.eval(), reference="matched RHF basis and energy zero", trained=True)
result = solver.solve(z, positions)  # auto -> tensor_field, no EN calls
engine = PERCMLIP(model.eval())
energy, forces = engine.evaluate(z, positions)
# A separately calibrated smooth score can route to a matched teacher:
# engine = PERCMLIP(model.eval(), reference=teacher, score=score)
```

Native methods remain explicit reference controls. The existing auto dispatch
without a trained model remains a reference calculation: untrained weights
do not constitute an automatic physical solver.

The field width, iteration count, cutoff, state convention and degree cap
are checkpoint configuration and should be recorded with the weights.
Do not change them along an MD trajectory. No pretrained weights are
provided. For distinct charge/spin surfaces train separate models; the
state check does not enforce fermionic representability or total spin.

## Costs and gates

For n atoms, m edges, g channels and I field iterations the stationary
propagation uses O(I*(n+m)*g) arithmetic and O((n+m)*g) coefficient storage.
The current differentiable unroll uses O(I*(n+m)*g) intermediate memory;
edge encoders and CPU discovery have additional cost. A uniform field
contraction rate follows from the design, not a uniform approximation
rank or guaranteed size-independent global tolerance. The absolute residual
can demand more iterations as n grows.

Limitations: neither unscreened long-range Coulomb asymptotics, explicit
electron density/fermionic state, excited states, periodic electrostatics,
nor reference accuracy are implied by this local field model. Add a matched
physical long-range field functional before charged or extended-system use,
not a second correlated energy. Validate on held-out hydrogen-chain
geometries and sizes, carbonic anhydrase reference reaction paths, Fe2S2
and nitrogenase. Record reference error, force finite differences, wall
time, peak memory, field width and fallback frequency against the native
solver. Strong-mode promotion, DNC reuse, higher irreducible ranks, global
field coupling and true orbital/operator observables remain follow-on work.

```bash
python -m pytest -o addopts='' -q tests/test_perc_field_stationary.py tests/test_perc_tensor_field_network.py
```

The independent NumPy core regression compares against SciPy BFGS,
checks the analytic field gradient, a connected three-site increment, and
disconnected size consistency. Full PyTorch tests cover rotational and
permutation equivariance, force finite differences, force training, cutoff
continuity, degree bounds, default dispatcher and reference-free inference.
MD and molecular accuracy are not demonstrated by these synthetic tests.
