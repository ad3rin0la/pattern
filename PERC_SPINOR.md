# Molecular spinor geometry

Use one SU(2) frame per orthonormal spatial orbital. The default frame is
identity. This example solves the half-filled Hubbard dimer (electronic
energy in units of the hopping magnitude).

```python
import torch
from tope.quantum.perc import SpinorHamiltonian, SpinorBundle, spin_rotation

frames = SpinorBundle(spin_rotation(torch.eye(3)[:2]))
eri = torch.zeros((2,)*4, dtype=torch.double)
eri[0,0,0,0] = eri[1,1,1,1] = 4
ham = SpinorHamiltonian.from_spatial([[0., -1.], [-1., 0.]], eri, frames)
result = ham.solve([1,0,0,1], [[0,0,0], [1,0,0]], twoS=0)
assert abs(result.energy - (2 - 8**0.5)) < 1e-9
```

For external local blocks use SpinorHamiltonian(frames, blocks, eri).
The (i,j) block acts from j to i in up/down order. The solver checks
U_i† H_ij U_j = h_ij I and real symmetric h. Supply real spatial ERIs
in chemists' convention in the common frame. The existing Jordan-Wigner
compiler constructs both spin channels there. Occupations, observables
and the returned tree use that same common frame. The default solver
uses adaptive SU(2) × U(1) tree sweeps. Existing term and MPO inputs
remain supported by molecular_su2_dmrg.

SpinorBundle.from_links(n, links) integrates a flat connection on CPU.
Use double precision. Disconnected components need consistent root
conventions for any intercomponent couplings. temporal(previous) changes
spin coordinates on matched orbitals only. It does not track orbital motion.
The Laplacian acts on an (n,2) field with undirected edges listed once.

This reference path expands dense spatial ERIs to product terms, detaches
integrals, and solves on CPU. It excludes general spin-orbit interactions,
nontrivial spin holonomy and complex spatial hopping. The tree truncation
audit is relative to a larger variational calculation. It gives no general
ground-state error bound. Run python -m pytest tests/test_perc_spinor.py.
