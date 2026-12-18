# Matrix-free Hamiltonian action

Use real restricted spatial integrals (chemist ordering) on CPU and a
float64 or complex128 TensorPurification. Each physical leg is a spatial
orbital in the order empty, beta, alpha, double. The right boundary can
carry a shared ancilla. Determinant-string sites from the earlier two-site
benchmark require explicit fermionic reordering first.

```python
from tope.quantum.perc.solver import PERCSolver
from tope.quantum.perc.compression.direct_integrals import IntegralColumns
from tope.quantum.perc.matrix_free import ElectronicOperator

source, sector = IntegralColumns.fcidump(path)
op = ElectronicOperator(source, tol=1e-12)
result = PERCSolver().apply_electronic(
    op, state, bond=32, max_bond=64, atol=1e-9, shift=op.constant
)
```

For a direct integral provider, use IntegralColumns(h, diagonal, column,
constant) with the lower triangle ordered by row. The operator caches the
Cholesky factors and builds one density MPO at a time. For spin-summed
one-body operator E and pair factors L, it applies

    H = constant + E(h - sum(L @ L)/2) + sum(E(L) E(L))/2

The output cores retain the scale of (H - shift)X, including zero. Energy
includes the constant and removes the shift. Residual is the relative-to-input
Frobenius norm of the rounded action minus its Rayleigh projection. For a
mixed purification this measures energy dispersion, not stationarity of a
density matrix. No dense determinant array is needed during application.

Each truncation uses canonical QR/SVD. The first truncation in each square is
weighted by an upper bound on the density operator norm, twice the sum of
absolute spatial eigenvalues. Subsequent triangle inequalities give
rounding_bound in absolute action units, excluding floating point error and
integral approximation. pair_remainder is a pair-diagonal diagnostic only.
The adaptive call rejects an unmet rounding budget. Fixed bond calls return
diagnostics even when inaccurate. Intermediate bonds can reach MPO width
times state rank. No particle-sector projection is performed after truncation.

## Validation

Run from the repository root with the original SI 002 file described in
README.md and the isolated relay assumptions in CONTINUATION.md.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.carbonic_anhydrase.matrix_free --relay ct5c00022_si_002.txt --bond 32 --max-bond 64
```

The benchmark uses PySCF iterative FCI to supply a state and compares the
action against its independent spin-string contraction. Only the benchmark
expands the spatial state and supplies full ERIs. The output action error
is the vector 2-norm in Hartree. The six-site input permits exact rank 64.
This checks operator application, not end-to-end matrix-free eigenstate
optimization, speedup, or the full enzyme. The existing dense Davidson and
DNC training paths are unchanged.
