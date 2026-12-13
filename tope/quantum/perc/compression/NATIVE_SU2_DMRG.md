# Native SU(2) x U(1) tree DMRG

The solver starts from random reduced Clebsch–Gordan intertwiners with
fusion-rule-generated irreps, not an FCI vector. For each active internal
node it contracts bra/ket environments, projects the magnetic effective
Hamiltonian and norm onto the reduced parameter space, removes numerical
null modes and solves a generalized Ritz problem. Forward/backward one-node
sweeps update the intertwiners. Total particle number, total spin and spin
projection are structural constraints. All quantities are real CPU float64.

`adaptive_su2_dmrg` solves bounded high-cap candidate charts, generates
additional trees from optional pilot pair-observable affinities, then
canonicalizes and projects bond density matrices within each spin multiplet.
Each trial is audited on complete supplied Hamiltonian/observable operators.
Uniform caps are followed by greedy individual bond proposals; optional
energy refinement uses additional one-node sweeps. Lowest weighted resource
cost among feasible candidates is returned. The reference is the lowest
energy among completed high-cap candidates unless `audit_reference` supplies
energy and all observable values. Neither a converged sweep nor a passed
internal audit certifies global ground-state accuracy.

Product terms support arbitrary ordered binary trees through exact graded
fermionic permutation of parity-definite local operators. Direct native MPOs
support contiguous ordered interval trees, using MPO boundary indices in
local environments rather than expanding the MPO into product terms.
`molecular_su2_dmrg` groups interleaved native spin-orbital terms or MPOs,
uses occupations for N and M, and takes `twoS=2*S` explicitly. No reference
wavefunction required. For other spin-coupled sites use `SU2TreeDMRG` or
`adaptive_su2_dmrg` directly. `cap` is a maximum multiplicity per irrep,
not total magnetic bond rank. Geometry/mean-width/correlation costs are
proxies; pair-observable pilot affinities are not quantum mutual information.

```python
from tope.quantum.perc.correlated import molecular_terms, molecular_su2_dmrg
terms = molecular_terms(h, eri)
result = molecular_su2_dmrg(
    terms, occupations, orbital_positions, twoS=0,
    caps=(1, 2, 4), sweeps=6, refine_sweeps=2,
    observables=observable_terms, tolerances=observable_tolerances,
    energy_tol=1e-6,
)
print(result.energy, result.model.tree, result.errors)
```

Energies exclude a constant unless explicitly included in the Hamiltonian.
The solver never constructs a global state/operator. Local CG tensors and
magnetic environments are expanded; local reduced basis and dense local
matrix allocations are capped. This is not a fully reduced Wigner-6j MPO
engine, two-node merged sweep, unrestricted graph solver, or in-place
recoupling implementation. Large local environments can still be expensive.
Topology changes are independent variational solves; no Wigner recoupling
warm start yet. No hardware speedup over optimized DMRG is claimed.

## Validation

Eight standalone tests passed (spin chain, Hubbard dimer, nonlocal pairs,
fermionic reorder, failed truncation rejection, direct MPO, pilot topology
and 20-site state, external-reference rejection). Full repository CI unrun.

Fe2S2 CAS(4e,4o): independent FCI -116.15474998779433 Ha; high-cap native
sweep -116.15474998779433 Ha; selected cap-two -116.15474940585823 Ha.
Selected energy error 5.81936e-7 Ha, max charge error 1.75250e-6, max pair
spin error 2.41334e-6. Same-chain high-cap 112 reduced coefficients, selected
37. Cap one rejected (energy error 4.05929e-5 Ha). 732 compact product terms.
Integral data inherited from BenchmarkQC; orbital coordinates are unit-index
proxies. FeH reduced-space run exceeded the execution budget; FeS was not
reached. The benchmark script accepts a system substring, e.g.
`python -m tope.quantum.perc.compression.benchmark_su2_dmrg Fe2S2`.

Six nonlocal spin singlet sites: pilot chain generated pair-clustered trees;
exact energy -2.25, 27 -> 13 reduced coefficients, all pair spin observables
matched. Twenty-site independent singlet test: -7.5, 76 local solves, max
reduced local dimension 28, no global vector (2^20 amplitudes). These are
controlled small molecular and factorized spin benchmarks, not proof of
scalability to large active spaces.
