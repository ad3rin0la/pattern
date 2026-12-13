# Reduced Wigner environment and adaptive SU(2) tree-DMRG

Reference CPU real-float64 implementation. The previous solver remains available. Use `adaptive_reduced_dmrg` or `molecular_reduced_dmrg` (native spin-orbital ProductTerm/MPO adapter), or select `engine="reduced"` in the native entry points. `backend="reduced"` uses irreducible Wigner environments; `backend="magnetic"` uses matrix-free magnetic local environments and is faster for the tested small systems.

## Mathematics and implementation

* Wigner–Eckart convention: `<J' M' | T^k_q | J M> = CG(J M,k q;J' M') R`. Magnetic state indices are decomposed at the local leaves. Reduced environment keys are `(bra (N,2S), ket (N,2S), 2k)`; arrays carry multiplicity indices, irreducible operator component q, and product-batch or MPO virtual indices. Fusion uses cached 9j coefficients and CG coupling of operator components. Real-valued local operators only, as in the original solver. No global dense states or Hamiltonians. The reduced local matvec differentiates the quadratic contraction; this is a correct but slow reference implementation with repeated traversal and autograd. Tiny local components below 1e-15 are skipped. Final audits and current observable truncation can still expand local magnetic arrays.
* Local generalized Lanczos: SciPy `eigsh` applies the local H operator in the whitened reduced coordinate space. Dense norm metric/eigendecomposition and whitening matrix remain. The dimensions 1 and 2 use direct dense local solves. Cached magnetic environments stream when cache estimate exceeds the configured element budget; not a complete process-memory cap.
* Two-node updates expand the child to an identity map in its complete fusion space, absorb its old blocks into its parent, solve the combined parent tensor, then canonicalize and try observable-sensitive truncation. If compression fails, the enlarged untruncated solution is retained. Preflight checks local reduced and block budgets. This is a bounded adjacent-node update, not a production two-site DMRG sweep with all possible sectors dynamically discovered on every edge.
* Wigner 6j recoupling rotates `((A,B),C)` to `(A,(B,C))` using the exact change of coupling basis, without reconstructing the state. New bond may grow, and later canonicalization removes inactive multiplicity dimensions. Current driver tries right rotations from a pilot, not arbitrary topology changes or inverse rotations.
* Graded adjacent MPO swaps contract two local cores, apply parity signs on bra and ket and split via SVD. No expansion into product terms. MPO order follows the tree leaf traversal, with cores indexed by original site identifiers. Local discarded norms are reported and a rank cap that would exceed the supplied local tolerance fails. These norms are not a global MPO error guarantee; external references or independent unpermuted contractions remain necessary for strong error certification.
* Observable truncation uses norm density plus a positive semidefinite proxy made from the absolute symmetric gradient of normalized observable expectations with respect to a bond projector. Both sides of the bond are contracted, including MPO virtual indices. The proxy is not a true response-state RDM or a rigorous bound. Full post-projection energy and all observable audits are mandatory against the pilot or explicit external targets. The search is finite, not globally optimal. `cells`, `correlation` and `pair_observables` condition topology and resource scoring. Physical geometry requires actual orbital centers; index coordinates in molecular tests are proxies.
* `reduced_blocks.cpp` is an optional C++17 kernel for accumulating reduced multiplicity Gram blocks. `NativeGram(build_native(path))` enables it in canonicalization; compiler and writable output path required. No PyTorch C++ ABI required. It does not implement the entire Wigner environment kernel. Benchmarked against PyTorch and no significant speed advantage measured.

## Example

```python
from tope.quantum.perc.compression import molecular_reduced_dmrg
result = molecular_reduced_dmrg(
    hamiltonian, occupations, orbital_positions, twoS=0,
    cap=4, compression_caps=(1, 2, 3), backend="reduced",
    sweeps=4, two_node_budget=2, rotation_budget=2,
    observables=observable_terms, tolerances=tolerances,
    energy_tol=1e-5, local_limit=512,
)
```

## Validation

17 standalone tests (9 new + 8 previous) passed on one CPU thread with PyTorch 2.10.0, SciPy 1.17.0, SymPy 1.14.0. Full repository CI not executed. `benchmark_reduced_engine.py` writes `reduced_engine_results.json`. Six-site Heisenberg energy matches independent diagonalization at ~1e-15; dense local 0.203 s, matrix-free magnetic 0.219 s, reduced Wigner reference 10.23 s on this run. C++ Gram ~252 us versus PyTorch ~252 us on 20 128x16 blocks, max absolute error 6.8e-12 (summation order); no demonstrated acceleration. Two-node example opens more channels and rejects a projection with 5.0e-4 energy and 8.55e-4 pair errors. Fe2S2 CAS(4e,4o) matrix-free magnetic result -116.15474767911759 Ha versus independent FCI -116.15474998779433 Ha, 37 reduced coefficients, max charge error 1.09e-5, max spin error 2.23e-5; all tolerances met. This benchmark used the native matrix-free magnetic backend, not the slow fully reduced backend.

## Larger Fe2S2 source and limitation

Source: [Li and Chan iron-sulfur FCIDUMP repository](https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters), `Fe2S2_and_Fe4S4/Fe2S2/fe2s2`, blob `40d15c3ba7b65d45f7c118bdda2801a2faae4fe1`. Header NORB=20 NELEC=30 MS2=0, 22,155 two-body, 210 one-body and one constant record (constant zero). The published active-space reference is -116.6056091 Ha (separate core -4976.26532397 Ha). The raw archive is not included. `large_cas_projection.py` reads a user-supplied FCIDUMP to project onto singly occupied Fe 3d orbitals 2–6 and 13–17 (one-based), all others doubly occupied. This gives 10 spin-1/2 sites with total spin zero, and exchange terms -2(ij|ji) S_i·S_j plus the derived fixed-occupation constant. `fe2s2_projected_integrals.json` records the derived exchange coefficients and source provenance. Full-CAS M=0 determinant space has 240,374,016 states and the singlet multiplicity is 52,581,816; the projected singlet space has only 42 states. No full charge-fluctuating CAS(30e,20o) DMRG was attempted to convergence: a practical factorized reduced Hamiltonian, environment caching, mixed canonical norm and scalable kernels remain required. The exact projected energy -115.95354126721213 Ha and matrix-free projected energy -115.95354125710637 Ha differ by 1.01e-8 Ha, but the projection misses 0.6520678327878642 Ha relative to the published full CAS. The 93-to-31 reduced coefficient truncation passed 1e-5 Ha energy and 1e-4 inter-Fe spin tolerances against the projected pilot. This is not full CAS validation. No larger active space calculation completed.

## Remaining performance work

Compile indexed Wigner fusion contraction plans, cache environments and operator decomposition by node, use a mixed-canonical metric and preconditioned iterative local solver, implement direct reduced downward environment and response-targeted density matrices, adapt SU(2)-compatible MPO factors with efficient integral-direct construction, and benchmark full active-space sweeps against independent reference. The current implementation is research reference software, not production DMRG.
