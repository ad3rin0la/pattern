# Geometry–topology–correlation TT compression

This offline reference selector is inspired by the November 24, 2026 manuscript
*Euclidean geometry in the asymptotic spectrum of tensors*. It does **not**
evaluate a general spectral point.

For a proposed mode permutation p, TT bond ranks r and normalized Euclidean
distances d, the geometry term is sum_j d(p_j,p_{j+1}) log2(r_j).
The topology term is the mean fraction of supplied hyperedges split by each
prefix cut. The correlation term is the mean fraction of total pairwise mutual
information cut by each prefix. Users can override routing MI with an explicitly
nonnegative symmetric correlation matrix. Storage is total core elements divided
by dense tensor elements. The four weights apply in that order.

The candidate pool includes the original ordering and nearest-neighbor traversals
using geometry, hyperedge adjacency, MI and their joint score. Exhaustive
permutation enumeration is optional for up to six modes. For each ordering, the
TT-SVD truncation budget is allocated bond by bond, tightening it across
topologically/correlationally important cuts. Several cap and budget ladders
are searched. This is not an optimizer over arbitrary networks or all rank tuples.

Acceptance requires relative Frobenius error, maximum two-mode RDM Frobenius
error and each explicitly provided linear observable contraction error to meet
the requested tolerances (with 1e-12 numerical slack). No feasible candidate
raises ValueError. Pair RDMs assume normalized amplitude interpretation; do not
interpret operator-tensor RDMs as physical electronic states. A separate
mean_width helper estimates Gaussian mean width for hyperedges, exact for one
or two listed sites; it is not currently part of the selection objective.

## Example

```python
from tope.quantum.perc.compression import compress_geometric
result = compress_geometric(
    tensor, positions, cells=[(0, 2), (1, 3)],
    tensor_tol=1e-6, correlation_tol=1e-6,
    rank_caps=(1, 2, 4, 8),
)
tt = result.as_tensor_train()
# tt modes follow result.order; reconstruct restores the original axis order.
```

## Synthetic validation

Three interleaved Bell pairs on six equally spaced modes, float64, fixed
ordering versus joint search, weights (0.1, 2, 2, 1), tolerance 1e-9:

| Metric | Fixed | Joint |
| --- | ---: | ---: |
| TT coefficients | 168 | 24 |
| Max bond rank | 8 | 2 |
| Normalized geometry | 3.857142857 | 3.857142857 |
| Topology | 0.6 | 0.2 |
| Correlation | 0.6 | 0.2 |
| Relative error | 5.60e-16 | 1.92e-16 |
| Max pair RDM error | 4.78e-16 | 2.00e-16 |

Six standalone tests passed locally. Full package import/integration and CI were
not executed in the local sandbox; the repository test also checks the existing
TensorTrain adapter.

## Limitations and next work

Small dense reference tensors only (default 65,536 entries and pair RDM
dimension cap 256). Search overhead is not included in storage or a measured
speedup. Discrete topology/rank selection must remain outside differentiable
MD; smooth conservative resolution requires aligned fixed charts and transition
forces. Pair RDM checks cannot guarantee arbitrary higher-order correlations.
Validate on real correlated wavefunctions and physical spin/response probes,
then extend to sparse TT/MPO inputs, hierarchical networks, Hasse incidence
and observable-specific rank/order controllers. No general spectral price or
arithmetic robustness theorem is claimed by this implementation.
