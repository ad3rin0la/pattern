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
CUDA and MPS tests skip without hardware. The constructor is untrained. See the H2 checkpoint below.

## Calibrated H2 readout and analytic DMRG

```python
import torch
from tope.quantum.perc.calibrate_memory import load_h2
from tope.quantum.perc.memory_dmrg import MemoryDMRG

model = load_h2()
z = torch.tensor([1, 1])
r = torch.tensor([[0., 0., 0.], [.74, 0., 0.]], dtype=torch.double)
prediction = model.predict(z, r)
teacher = MemoryDMRG(model.memory, ms=0)
label = teacher(z, r)
nearby = teacher(z, 1.01*r)
print(teacher.hits)
```

The checkpoint fits the tensor readout and scalar atomic bias by regularized
least squares with energy and all Cartesian force components. All other
features are frozen at initialization. Use CPU double for reported accuracy.
The 21 training distances are 0.55 through 1.55 angstrom in 0.05 increments.
The 20 test points are interval midpoints, each solved with an empty cache.
The JSON includes predictions, reference labels and absolute error summaries
in eV and eV/angstrom for the second atom's axial force. These are interpolation
errors against neutral H2 STO-3G DMRG at twice spin projection zero.
They do not measure basis error or transfer to other molecules.
Regenerate in the current directory with
`python -m tope.quantum.perc.calibrate_memory`. Pass the generated JSON path to
load_h2 to inspect a new fit. The default loads the adjacent repository file.

Use model.correlated(score, ms=0) for a smooth switch to MemoryDMRG with
a user-supplied differentiable invariant score. This leaves the original
adaptive() finite-difference fallback available. No gate has been calibrated.
The teacher keeps a bounded trajectory cache of canonical spatial MPS tensors
and charge labels. GyroMemory ranks matching atom order and spin slots using
the reference controller (identity initialization unless trained separately).
A read seeds the eigensolver. Only converged, energy-checked finite results
enter the cache. No speedup or ground-state guarantee follows from cache hits.

Analytic forces differentiate nuclear, one- and two-electron terms and
the symmetric overlap orthogonalization at fixed stationary MPS densities.
The streamed force implementation is limited to two through four spatial orbitals,
neutral STO-3G and a sufficient bond cap for untruncated states. Energy
convergence alone cannot certify stationarity near degeneracies.
Run `python -m pytest -q tests/test_perc_memory_dmrg.py` for restart,
checkpoint and independent force comparisons.

## H and He benchmark and learned reference retrieval

```python
import torch
from tope.quantum.perc.train_hhe import load_hhe, geometry
from tope.quantum.perc.memory_dmrg import MemoryDMRG

model = load_hhe(learned_retrieval=True)
z = torch.tensor([1, 2])
energy, forces = model.predict(z, geometry(.925))
teacher = MemoryDMRG(model.memory, ms=1)
for d in (.75, .95, .825):
    ref_energy, ref_forces = teacher(z, geometry(d))
print(teacher.last_slot)
```

Use ms=0 for H2 and He2 and ms=1 for neutral H–He. The diatomic checkpoint
covers only these sectors and 0.55 to 1.55 angstrom. Training fits one shared
linear readout and bias on frozen species-conditioned features, using both
energies and forces. Run `python -m tope.quantum.perc.train_hhe` on CPU to
regenerate hhe_memory.json in the working directory. Pass its path to load_hhe.
The committed file includes the controller, readout, all other relevant model
parameters and aggregate metrics. Use float64 to reproduce these values.

Each species pair has 21 cold STO-3G labels spaced 0.05 angstrom apart.
The 20 test points per pair are the intervening midpoints. Each errors entry
lists absolute energy error in eV and axial force error on atom 2 in eV/angstrom.
This tests interpolation on a single coordinate. No element or molecular
transfer, dissociation accuracy or agreement with experiment is established.

The query controller learns from squared overlaps of converged spatial MPS
coefficients in orbital index order. This is a restart similarity proxy, not
a physical overlap integral between different nuclear geometries. For H2
and H–He, six training anchors spaced 0.20 angstrom apart are candidates.
The other 15 training geometries per system supply classification labels.
He2 has a filled orbital space and no informative ranking. On held-out
midpoints the learned controller selected 38/40 top matches and identity
selected 40/40. Mean regret is the difference in squared overlap to the best
candidate. Keep identity by default. The opt-in flag changes reference lookup
only. These results measure selection quality, not solver wall time.

MemoryDMRG now contracts blocks of Jordan-Wigner strings against the MPS,
then applies a vector-Jacobian product to the corresponding integral entries.
Channels with zero current coefficient retain their derivatives. Neither
spin nor spatial two-body density matrices are assembled. The solver still
uses dense integrals, dense derivative workspaces and explicit product terms.
Blocks bound temporary observable storage but can require repeated derivative
passes. Run `python -m pytest -q tests/test_perc_streaming_force.py` to compare
against a small dense oracle, verify interpolation and exercise learned restarts.
