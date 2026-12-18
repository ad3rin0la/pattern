# Adaptive angular PERC with state continuation

From the repository root, use a separate instance for each trajectory.

```python
import torch
from tope.quantum.perc.continued_mlip import continued_angular

model = continued_angular("benchmarks/perc_angular", start=.05, stop=.15)
z = torch.tensor([1, 1])
x = torch.tensor([[0., 0., 0.], [.74, 0., 0.]], dtype=torch.double)
energy, forces = model.evaluate(z, x)
print(energy, forces, model.reference.full_solves, model.reference.reused)
```

The example thresholds are illustrative. The calibrated energy radius in eV/atom
controls a quintic switch with its force derivative. Force disagreement does
not trigger this gate. A confident committee can still miss a bad geometry.

The CPU float64 reference solves neutral STO-3G H2, H3, H4, HHe and He2 in
the minimum absolute spin projection sector. Ordered symmetric orthogonalized
orbitals identify coefficients across frames. The anchor is the last full
sector diagonalization. Residual directions enrich its Ritz space. A Frobenius
perturbation bound on the second eigenvalue and a Temple error test guard
reuse. Failed checks trigger fresh diagonalization. This controls energy
within the finite sector only. It does not certify forces or track excited states.

Numerical forces use a 0.0001 angstrom central difference and zero net
force to recover atom zero. This assumes an isolated molecule. Each correction
still constructs 6N-5 Hamiltonians. Reuse counts exclude small projected
solves. Direct diagonalization may be faster for tiny sectors. This experimental
path leaves the existing DMRG teacher unchanged.

Run `python -m pytest -q tests/test_continued_mlip.py`.
