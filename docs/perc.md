# PERC — Persistent Energetic Response Complex

The experimental `tope.quantum.perc` package accepts effective couplings on
arbitrary subsets of sites. PERC is the sole namespace for energetic coupling,
electronic response and native electronic-structure solvers. The separate legacy
package has been removed; migrate imports to `tope.quantum.perc` and use `PERC`.
Complete QM/MM and reactive molecular dynamics remain research directions.
Supply sparse coefficients directly when available,
or recover every coefficient from a complete binary energy table.

```python
from tope.quantum.perc import Coupling, PERC, binary_couplings

sites = (0, 1, 2, 3)
energies = [0.0] * 15 + [-3.0]  # kJ/mol, bit-mask order
coefficients = binary_couplings(energies, sites)
assert coefficients[sites] == -3.0

model = PERC(sites, [Coupling(sites, coefficients[sites])])
physical_cells, membership = model.membership(min_energy=2.0)
cells = model.closure(min_energy=2.0, max_rank=2)
edge_hodge = model.hodge(cells, rank=1)
intervals = model.persistence(max_rank=3)
```

For a subset \(S\), the coefficient is
\(J_S=\sum_{A\subseteq S}(-1)^{|S|-|A|}G(A)\), with sites outside \(A\) held at
their reference states. A compact sparse input avoids generating the full
\(2^n\) table. Pass a skeleton cap to bound the number of generated faces.
Closure faces inherit the highest energy magnitude of any selected coface in
the scalar filtration. Physical evidence and signed energy stay in the original
couplings. When interpreting degree \(k\) barcodes, include rank \(k+1\) cells to
capture deaths. Use repeated response slices for the second threshold.

## Phase-resolved response

- `dyson(chi0, coupling)` solves \((I-\chi_0 K)\chi=\chi_0\) and reports
  relative residual and the matrix condition number. `walk_orders` reports
  finite orders and the exact-solve remainder. Use `coherent_power` on amplitudes
  with common source, receiver, and observable conventions. Attribution depends
  on the partition of amplitudes and the chosen basis.
- `oscillator` evaluates the force response \(CD^{-1}C^\dagger\) with
  \(D=K-\omega^2M-i\omega\Gamma\) under the \(e^{-i\omega t}\) convention.
  A density response defined with the opposite perturbation sign changes the
  overall sign. For \(M=2,K=8,\Gamma=1,C=1\), the force response is \(1/8\)
  at zero and \(i/2\) at \(\omega=2\). The factor parameterization enforces
  positive inertia and stiffness and positive semidefinite damping.
- `QCCANN` applies optional invariant attention and a shared channel map to
  complex messages before their coherent sum. To use arbitrary physical
  hyperedges, use `membership.col` as source site indices and `membership.row`
  as target hyperedge indices. Supply a fiber map per edge. Maps transform as
  \(U'_{ij}=G_iU_{ij}G_j^\dagger\) when source and target frames change.
  `push_forward` also supports rectangular maps for split, pool and unpool
  operations. Split via multiple edge lists and merge by summing compatible target
  outputs.
- `mix_tones` applies a sparse ordered nth-order susceptibility tensor and sums
  amplitudes at common output frequency bins. Each row lists \(n\) input tone
  indices, and the normalization is \(1/n!\) for the derivative convention.
  Symmetric compressed tensors need permutation multiplicities in their supplied
  coefficients. Mixed-order models call this function once per order and combine
  outputs on the same bin grid. The susceptibility maps products of inputs to
  observables in the supplied basis.

The reference solver uses dense matrices. The implemented benchmarks cover 2-,
4-, and 7-body energies, the filling of a tetrahedral void by a 4-body cell,
4th- and 6th-order response, phase cancellation, block gauge covariance, and
the oscillator. Quantum-chemistry calibration, learned self-energies, and
large-system solver validation remain research milestones.

Run `python -m pytest -o addopts='' tests/test_perc.py`.

For the underlying CCNN operations, see the TDL book's
[Hasse graph interpretation of CCNNs](https://tdlbook.org/hasse-graph-interpretation-of-ccnns).

## Optional independent QM/MM reference adapters

`tope.quantum.perc.qmmm` retains `ElectronicCCANNAdapter`, `Block2Adapter` and
`QMResult` for independent numerical validation. Install optional PennyLane and
block2 separately and run `python -m perc_solver_validation` from the repository
root. The SCF adapter accepts coordinates in bohr and fixed point charges and
returns energy in hartree, density and orbitals. It does not supply analytic SCF
gradients or complete QM/MM embedding. Native PERC solvers are preferred;
`ReactiveHamiltonian` and `HigherOrderEmbedding` are shared native classes.
