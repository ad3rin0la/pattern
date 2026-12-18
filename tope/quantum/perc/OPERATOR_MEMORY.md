# PERC operator memory

This opt-in CPU double-precision model demonstrates a constrained DNC read.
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
grow quadratically in atom count and basis width respectively. No production
MD, multi-element discrimination or automatic CCANN solver integration.

Run `python -m pytest -q tests/test_perc_operator_memory.py`.
