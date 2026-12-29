# Quantum Poisson tensor fields — wavefunction backend

This research backend is a microscopic electronic calculation, rather than a
network trained only on molecular energies. It replaces explicit four-index
electron-repulsion tensors and determinant-vector sweeps with a free-space
Poisson field chart and PERC's existing charge-conserving MPS. It does **not**
remove Coulomb physics: the microscopic model is still the ordinary
nonrelativistic fixed-nuclei Hamiltonian. The nonlinear learned field
potential is a separate model, usable after independent calibration. No
learned weights are necessary for the quantum Poisson calculation.

## Field factorization

Each product of real contracted s orbitals is a sum of Gaussian charge
sources, with each primitive charge density normalized to unit integral.
For a source of total charge q, exponent a and center C, the electrostatic
potential is q erf(sqrt(a)|r-C|)/|r-C| (finite at its center). The mutual
Green metric of two unit Gaussian charge distributions is
erf(sqrt(ab/(a+b))|C-D|)/|C-D|. Thus Coulomb transport is untruncated
and includes correct monopole, dipole and higher multipole tails.

Build only the selected columns and diagonal of this positive charge
Green metric in the weighted symmetric orbital-pair basis. Adaptive
pivoted factorization gives channels L_Q and collective density operators
rho_Q = sum_{pq,s} L_Q[pq] a^dagger_{ps} a_{qs}. Normal ordering gives

    H = h - (1/2) sum_Q L_Q L_Q + (1/2) sum_Q rho_Q^2 + E_nuc

where the first two terms are one-electron operators. This self-interaction
subtraction is required, including in one-electron sectors. The native
charge-MPO automata execute these collective operators without a dense
four-index integral array. MPS sweeps return an antisymmetric pure state
with exact N_alpha and N_beta sectors; no explicit determinant vector is
required in the variational solve.

If S is the AO overlap, R is the positive-semidefinite residual Green
metric in the weighted pair basis, and N_e is the electron count, then the
operator difference on the N_e sector is bounded by

    ||delta H|| <= binomial(N_e,2) * trace(R) / lambda_min(S)^2.

Reason: every residual factor contributes its squared spectral norm at
most its squared Frobenius norm to a two-electron operator. Symmetric
orthogonalization increases the squared Frobenius norm of each factor
by at most lambda_min(S)^(-2). Summing over electron pairs proves the
bound. Add the existing MPO round-off/truncation error estimate to the
field bound and check the residual against the full represented operator.
The code rejects a field or operator rank cap that cannot meet its error
budget. The bounds assume exact arithmetic; the implementation uses
floating point and must be audited in ill-conditioned bases.

An eigenpair residual is not a ground-state proof. A sector lower bound
is required for that stronger claim; the small independent FCI oracle
establishes the observed ground-energy agreement in the regression cases.

## Usage (energy and electronic observables)

```python
from tope.quantum.perc import PERCSolver
solver = PERCSolver()
# Native quantum API: positions in bohr, energies in Hartree.
state = solver.solve_molecular_poisson_field(
    [1,1], [[0,0,0],[0,0,1.4]], spin=0,
    field_options={"tolerance":1e-9},
    tolerance=1e-7, max_rank=16, initial_rank=4,
)
if not state.certificate.eigenpair_converged:
    raise RuntimeError("electronic residual not converged")
print(state.certificate.energy, state.certificate.residual)
gamma = state.spin_rdm()
density = state.density([[0,0,.7],[0,0,4.]])
potential = state.potential([[0,0,20.]])
amplitude = state.amplitude([3,0])
psi = state.coordinate_wavefunction([[0,0,.1]],[[0,0,1.3]])

# Unified geometry API: angstrom/eV, energy ONLY.
out = solver.solve([1,1], [[0,0,0],[0,0,.74]],
                   method="poisson_quantum",forces=False)
```

Coordinate wavefunction readout explicitly expands a bounded number of
Slater terms for auditing; the solver state itself remains a tensor
network. It represents the normalized fixed-spin component and is
antisymmetric within each spin species. Spin projection is not total
spin adaptation. The 1-RDM yields a nonnegative electronic density with
the correct integrated electron count (up to numerical error), and its
Gaussian-source potential plus nuclear point charges is the full
isolated electrostatic potential. Full nuclear forces are not implemented
and explicit requests for them are rejected.

## Executed validation (NumPy/SciPy CPU; no PyTorch)

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/perc_poisson_quantum.py benchmarks/perc_poisson_quantum_results.json
python -m pytest -o addopts='' -q tests/test_perc_poisson_quantum.py
```

The benchmark computed independent direct four-index Gaussian integrals
using numerical 96-point Boys quadrature and independently diagonalized
the determinant Hamiltonian in the same (N_alpha,N_beta) sector and
orthonormal orbital frame. The dense integrals and determinants exist
**only in the validation oracle**. Results in the accompanying JSON:

| System | Energy (Ha) | Absolute FCI error (Ha) | Maximum spin 1-RDM error | Field channels |
|---|---:|---:|---:|---:|
| H2, R=1.4 bohr | -1.1372759436 | 6.7e-16 | 4.6e-15 | 3 |
| H2, R=6 bohr | -0.9334021770 | 9.9e-14 | 6.0e-13 | 3 |
| H2+, R=2 bohr | -0.5826953681 | 4.4e-16 | 3.4e-16 | 0 |
| HeH+, R=1.5 bohr | -2.8547950981 | 0 | 1.4e-15 | 3 |
| H4 chain, spacing=1.8 bohr | -2.1754111410 | 2.5e-14 | 1.5e-12 | 10 |

Squared overlap with the independent FCI wavefunctions was at least
1-1e-12 in all cases. All five electronic residuals passed 1e-7 Ha
(default benchmark operator rank cap 64, adaptive MPS rank cap 16).
The reported field ranks for the interacting examples are full
symmetric-pair rank: these numbers do **not** establish Coulomb
compression at scale. In a separate stretched-H2 test the discarded
rank-one field-channel error was checked against the dense full-sector
operator norm; the estimated bound covered the observed error.
An additional continuum check on atomic hydrogen used nested sets of 2,
6 and 9 uncontracted s Gaussians and compared against the exact 1s
wavefunction and -0.5 Ha ground energy. The energies were -0.4851271882,
-0.4995304799 and -0.4999655964 Ha; the final squared overlap with exact
1s by radial quadrature was 0.9999937779. This tests basis convergence
for a one-electron atom, not the continuum many-electron problem.

A nuclear/electronic charge test on H2+ gives r V(r)=0.9999891102 at
r=240 bohr; the leading error decreases quadratically in 1/r along the
chosen symmetry direction. A signed neutral Gaussian test yields the
correct dipole potential, and a triplet sector coordinate readout
changes sign on exchange of identical-spin coordinates. The separate
frontend dispatch regression requires the full PyTorch environment and
was not executed locally.

## Scaling and limitations

There are m=n(n+1)/2 symmetric AO product fields. With bounded primitive
contraction width, the field chart evaluates O(m r) Green entries and
stores O(m r) factors for r pivots, avoiding a four-index ERI array but
not guaranteeing small r. Orthogonalization, factor transformations,
orbital density readout, MPO assembly and MPS sweeps have additional
costs. The H4 test used operator rank 92 and state rank 16. There is no
demonstrated speedup or uniform rank bound; the measured validation time
includes the independent dense oracle, not an apples-to-apples speed test.

Only s-shell Gaussian contractions, isolated nonrelativistic systems
and static fixed-nuclei electronic states are currently implemented.
These are matched finite-basis tests, not continuum-complete exact
energies or validation of enzymes, transition metals, periodic cells,
relativity, forces or dynamics. Long-range electrostatic potentials
have correct Coulomb asymptotics for the computed density; a Gaussian
basis does not necessarily have the exact far-tail of the true
continuum wavefunction. Full electronic correlation is represented by
the MPS only to its audited rank and finite-basis accuracy.

Next: general Cartesian/spherical angular source multipoles; hierarchical
far-field Poisson transfer and matrix-free local contractions rather
than enlarged MPOs; spin-adapted wavefunctions, orbital adaptation,
independent basis convergence and correlated analytic gradients; then
carbonic anhydrase, Fe2S2 and nitrogenase. Train the nonlinear field
network and Transformer/DNC to propose physical generators and state
warm starts rather than overwrite the quantum state or double-count
correlation. Keep exact residual and electrostatic checks as acceptance
gates.
