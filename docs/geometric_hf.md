# Geometric PERC solvers

Use real spatial AO integrals in atomic units and double precision. Both
RHF and UHF default to overlap-metric occupied frame updates. Pass
`update="density"` for legacy mixing.

```python
from tope.quantum.perc import ManyBodyInteraction, SCFMemory, orbital_paired_ci
from tope.quantum.perc.electronic import rhf

op = ManyBodyInteraction(len(h), terms)
policy = SCFMemory().to(h)
result = rhf(h, op, overlap, electrons, incidence=B, controller=policy)
energy, orbitals, states, amplitudes, grad = orbital_paired_ci(h, op, overlap, electrons)
```

B is an edge by orbital incidence matrix in the symmetric orthonormal
basis. Scale its rows by square roots of edge weights. RHF applies
the screened inverse of I + BᵀB to the tangent displacement. Omit B
for aligned frame interpolation. Use a separate policy per trajectory.
The optional policy starts untrained. Its forward method takes log1p
commutator norm, log1p density displacement and reciprocal step number.
The solver updates memory without backpropagating through SCF.

Paired CI independently initializes from RHF and alternates exact
diagonalization with orbital optimization via L-BFGS. It includes only
doubly occupied or empty orbitals in each configuration. The final
gradient measures orbital parameter stationarity. It does not bound
the error from omitted configurations. Use small spaces only.

## Effective many-body Hamiltonian

A ManyBodyInteraction is required as the second argument for rhf, uhf or
orbital_paired_ci. For molecular_rhf and molecular_uhf use interaction=op
to skip electron repulsion integrals entirely. The core and nuclear
energies are retained. No interaction terms are inferred from geometry.

```python
from tope.quantum.perc import ManyBodyInteraction
from tope.quantum.perc.integrals import molecular_rhf

# Illustrative three-electron occupancy terms for four H atoms in STO-3G.
terms = [(m, m, 0.03) for m in [(0,1,2), (0,1,3)]]
op = ManyBodyInteraction(4, terms)
result = molecular_rhf([1]*4, [[0,0,z] for z in (0.,1.4,3.,4.4)], interaction=op)
```

Use interleaved alpha/beta indices in the symmetric orthogonalized AO basis.
Each tuple (I,J,g) contributes g times the Hermitian average of the ordered
creation string I followed by the reversed annihilation string J and its
adjoint. Count each Hermitian pair once. Use real spin-projection-conserving
terms. HF contracts density minors and differentiates the energy. Paired CI
uses bordered determinants. These are reference contractions, with no
calibration, force implementation or long-range accuracy guarantee.

## Compatibility

Dense tensors and Cholesky factors are no longer HF inputs. Polarizable
embedding accepts interaction=op. For warm starts build both integral
records using molecular_integrals(..., eri_format=op). Conventional
analytic and device RHF forces are incompatible. For fixed coefficients
use finite_difference_forces(..., interaction=op). Geometry-dependent
coefficients require rebuilding the interaction at each displaced geometry.
