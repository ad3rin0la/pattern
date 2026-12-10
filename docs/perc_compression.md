# PERC compressed-operator architecture

Native algorithms under tope/quantum/perc/compression. The goal is to
operate in compressed representations, not to build a dense tensor and
then archive it. These are reference implementations; no large-scale
speedup or accuracy has been measured by this change.

## Capability map

| Capability | API | Scope and limitations |
| --- | --- | --- |
| Integral-direct Cholesky | molecular_integrals(..., eri_format="cholesky"), ERIFactors | Pivot columns and residual diagonal; dense ERIs never allocated in this mode. O(pair-count x rank) packed storage, not linear scaling. |
| Factorized SCF/DFT | molecular_rhf, molecular_rks with eri_format="cholesky" | J/K batches and J-only RKS; no dense reconstruction. Analytic derivatives of truncated factors are not implemented. |
| Compressed DMRG Hamiltonians | factorized_molecular_mpo, sector_dmrg(MPO, ...) | Native operator sum/product/TT rounding, matrix-free local actions; alpha/beta sector-projected state optimization, not fully block-sparse MPO or SU(2). |
| Tensor hypercontraction | fit_thc(factors,X), THCFactors | Project onto caller-supplied AO interpolation columns, PSD central metric; no automatic ISDF point selection. J/K consume THC directly. |
| Arbitrary-order tensors | tt_from_sparse, tt_from_products, nbody_mpo | Incremental SVD rounding without dense N-dimensional input; general sparse ordered fermionic monomials. Not black-box TT-cross. |
| Hasse network | HasseNetwork, contract_network | Selected-poset cover edges and bounded greedy contraction; no full simplex closure, not optimal treewidth or automatic learned factors. |
| RDM cumulants | rdm_element, observable, sparse_cumulant2 | Direct arbitrary-order matrix elements/observables, sparse two-body cumulant only; general higher-order cumulant decomposition not included. |
| Predictive reuse | orbital_residual, mps_residual, predict_tensor, warm_start_rhf | Gauge-aligned numerical residuals, cross-basis projection and mandatory SCF reconvergence; not a bitwise lossless TufaZip codec or trained predictor. |
| Adaptive order/rank | Candidate, allocate | Discrete greedy upgrades with supplied additive error bound; explicit unmet-budget status; not an automatically calibrated CCANN controller. |
| Hierarchical dynamics | MassHierarchy, schur_action | Nested group translations, mass-weighted projection, fixed-manifold Verlet, force residual and omitted kinetic energy; no memory-kernel/thermostat/production adaptive dynamics. |

## Compressed native electronic structure

```python
from tope.quantum.perc import molecular_integrals, molecular_rhf, ao_to_mo, sector_dmrg
from tope.quantum.perc.compression import factorized_molecular_mpo, rdm_element
z = [1, 1]
R = [[0., 0., 0.], [0., 0., 1.4]]  # bohr
ints = molecular_integrals(z,R,eri_format="cholesky",cholesky_tolerance=1e-9)
hf = molecular_rhf(z,R,eri_format="cholesky")
h, factors = ao_to_mo(ints.core,ints.eri,hf.orbitals)
H, diagnostics = factorized_molecular_mpo(h,factors,max_rank=32)
e, psi, history = sector_dmrg(H,[1,1,0,0],bond_dim=16)
total = e + ints.constant
occupation = rdm_element(psi,(0,),(0,))
```

All electronic quantities use atomic units. Cholesky pair ordering is
unscaled triangular (p>=q). The diagonal residual bounds residual metric
entries for a positive-semidefinite metric; it does not bound SCF/DMRG force
or energy error directly. A rank cap that prevents convergence raises.
The legacy AO cap remains by default; raise max_ao deliberately for
factorized experiments. The Gaussian kernel is still scalar/reference CPU.

Factorized MPO uses H2 = sum_x (rho_x^2 - onebody(L_x L_x))/2. It never
materializes an ERI tensor; operator products are capped before local
allocation. Every rounding event is logged; errors of products are not
simply additive, and Hermitization can double the final MPO ranks.
Validate observables with rank refinement. Sector projection constrains
the MPS but does not imply that approximate MPO cores carry exact
symmetry labels. This is not yet a production-quality DMRG implementation.

THC factor residual is measured on weighted AO pair factors rather than
dense integrals. Its Z matrix is PSD, but the selected X may not yield
accurate energies, especially in unseen geometries.

## Arbitrary-order and Hasse networks

```python
from tope.quantum.perc.compression import tt_from_sparse, HasseNetwork
tt,err = tt_from_sparse((3,)*6,[((0,)*6,2.),((1,)*6,-3.)],max_rank=8)
net = HasseNetwork([(0,),(1,),(0,1)])
```

Every physical interaction subset can be associated with a tensor factor;
Hasse cover incidence determines auxiliary bonds. Use a supplied sparse
poset and explicit factor scopes. TensorTrain errors are Frobenius
rounding norms; use a dual observable norm or reference comparison to
translate them to physical errors. Sparse cumulant entries alone do not
guarantee fermionic representability.

## Adaptive simulation controls

Gauge alignment removes representation redundancy; the physical residual
must still be checked. warm_start_rhf uses actual cross-geometry AO
overlap and always re-solves SCF at the new geometry. Predictive reuse is
not yet integrated into an automatic trajectory engine.

allocate requires comparable conservative errors and costs supplied by
the caller; no uncalibrated neural score is treated as a certified bound.
MassHierarchy projects mass-weighted coordinates onto nested group
translations. Unresolved positions are fixed and omitted kinetic energy
reported. Do not change the manifold in the middle of production sampling
without accounting for energy and ensemble changes.

## Validation and roadmap

Run python -m pytest -o addopts='' tests/test_perc_compression.py.
Reference tests compare dense versus compressed integrals and RHF/RKS,
THC contractions, factorized MPO sector energy, RDM and n-body observables,
TT entries, Hasse contractions, gauge warm starts and reduced dynamics.
Tests are authored; execution results are not claimed.

Future priorities: direct Schwarz screening and shell vectorization;
analytic factor derivatives, adaptive THC/ISDF; block-sparse MPO symmetry
and contraction environments; TT-cross and hierarchical Tucker/TTN;
learned gauge-aware residual coding and active-learning calibration;
multiscale memory kernels, reciprocal coupling, dynamic rank/level
transitions, periodic electrostatics and production-scale benchmarks.
