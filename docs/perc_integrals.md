# Native PERC molecular integrals

`tope.quantum.perc.integrals` generates overlap, kinetic, electron–nuclear
attraction and electron repulsion integrals using normalized contracted
Cartesian Gaussian basis functions and McMurchie–Davidson Hermite recurrences.
Boys functions use SciPy special functions; the molecular integral algorithms
are implemented here, without external quantum-chemistry solvers.

```python
from tope.quantum.perc import molecular_integrals, molecular_rhf, BOHR_PER_ANGSTROM
R = [[0.,0.,0.], [0.,0.,0.74*BOHR_PER_ANGSTROM]]
ints = molecular_integrals([1,1], R)
result = molecular_rhf([1,1], R)
print(result.energy.item())  # reference: about -1.116759 hartree
```

All coordinates are bohr, energies hartree, ERIs spatial chemists' notation.
STO-3G built-in data support H–Ne; custom contracted Cartesian shells or local
Basis Set Exchange JSON support other all-electron basis sets (including
higher angular momentum, interpreted as Cartesian, not spherical).
Fixed MM charges contribute electronic and nuclear electrostatics.
Use `finite_difference_forces` for a reference nuclear force with all
integrals and RHF recomputed at displaced geometries. It includes basis
motion numerically but is not analytic or differentiable through autograd.
MM–MM energy, link atoms, MM forces, polarizable embedding and periodic
electrostatics remain unimplemented.

The implementation is dense CPU float64, with an explicit AO cap, eightfold
ERI symmetry and bounded Hermite coefficient cache. Screening, shell-block
vectorization, density fitting, analytic integral derivatives/Pulay forces,
open-shell SCF, DFT, spherical transforms and ECPs remain future work.

Run: `python -m pytest -o addopts='' tests/test_perc_integrals.py`.
These are reference tests, not a claim of validated production QM/MM.
