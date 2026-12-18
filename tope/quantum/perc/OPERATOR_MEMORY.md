# PERC operator memory

This opt-in floating-point model demonstrates a constrained DNC read.
Run from the repository root with PyTorch and NumPy installed.

```python
import torch
from tope.quantum.perc.operator_memory import OperatorMemory

model = OperatorMemory([0., 1., 2.], precision=.8, dimension=2, rank=2)
xyz = torch.tensor([[0., 0., 0.], [1., .2, 0.]], dtype=torch.double)
energy, forces = model.energy_forces(xyz, create_graph=True)
# Example gradient flow only. Replace both zero targets with reference data.
(energy.square() + forces.square().mean()).backward()
```

The physical bank maps identical atoms to unordered squared distances.
Basis centers have units of length squared and precision has units of inverse
length to the fourth power. The differential bank returns Gaussian values
and their first two derivatives with respect to squared distance. Forces use
the analytical slopes and the full learned response to the pooled features.
For a Cartesian Hessian-vector product use
`model.differential.hvp(model(x), x, v)` with x requiring gradients.

The algebra bank permits only single features and unique quadratic products.
The controller addresses fixed GyroMemory keys and the tensor bank maps the
read probabilities to word coefficients through two trainable factors.
The reference bank uses a separate trainable lookup. Call
`model.discover(xyz, apply_h, oracle, ceiling=...)` between evaluations
with a block Hamiltonian action and a trusted state provider. Use separate
instances for distinct orbital frames, sectors and dimensions. A residual
alone cannot distinguish an excited eigenstate. Reference writes do not
correct model energies or forces. Save all banks with model.state_dict().

This is an untrained standalone prototype. Pair pooling loses geometric
information and does not guarantee size consistency. Pair and word counts
grow quadratically in atom count and basis width respectively. See MemoryCCANN below for explicit integration. No production
MD accuracy is established.

Run `python -m pytest -q tests/test_perc_operator_memory.py`.

## Integrated CCANN and electronic correction

```python
from tope.quantum.perc.memory_ccann import MemoryCCANN

net = MemoryCCANN(model, kmax=4, width=16)
z = torch.tensor([1, 1])
x = torch.tensor([[0., 0., 0.], [.74, 0., 0.]], dtype=torch.double)
e, f = net.predict(z, x, training=True)
# Illustrative H2 switch only. Calibrate the gate and energy zero before use.
def score(z, x):
    return ((x[1]-x[0]).norm() - .64)/.20
surface = net.adaptive(score, ms=0)
corrected_energy, corrected_force = surface.evaluate(z, x)
```

MemoryCCANN inherits PERCCCANN.loss and accepts explicit physical cells in
forward. predict batches the default pair plan. The additive memory energy
uses species embeddings and equal-weight Jacobi hyperradius plus angular
Laplacian channels at even K through kmax. K=2 can vanish by symmetry.
The residual is global, quadratic in pair enumeration cost with atom count,
and may violate dissociation limits. Keep atom identities and units consistent.
The integrated path differentiates the entire scalar via PyTorch.

Use net.float().to(device) and move z and x.float() to CUDA or MPS.
Keep the CPU reference dictionary in complex128. The network and reference
solver have distinct execution paths. SpinTeacher runs on CPU with finite
difference forces and does not warm-start from the dictionary. Its default
integral basis and spin sector limit supported systems. ms is twice spin
projection. A custom reference(z, x) must accept CPU inputs and return
total energy (eV) and forces (eV/angstrom) as tensors. PERCMLIP uses the
network below score 0, the teacher above 1, and a quintic blend with
the switching force between them. Evaluation detaches outputs.
For training use net.loss with matched electronic labels.

Run python -m pytest -q tests/test_perc_memory_ccann.py from the repo root.
CUDA and MPS tests skip without hardware. No weights or calibrated gate supplied.
