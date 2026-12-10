# Advanced transition-metal PERC reference development

This branch extends the initial metal implementation. All algorithms are
experimental. Atomic units for electronic and electrostatic modules; eV and
angstrom for learned potentials. The default branch is not changed.

| Priority | New implementation | Remaining boundary |
| --- | --- | --- |
| State-specific SCF | Native real occupied-virtual Hessian, Newton/trust line search, root overlap audit | No general complex/spin-flip stability, no global state guarantee; dense small-space cap |
| Spin DMRG-SCF | Native fixed-Ms MPS, S-minus S-plus penalty, measured spin purity, inactive/active/virtual rotations | Not SU(2)-adapted tensor storage; explicit RDMs limit to 8 active orbitals; no state averaging |
| Correlated response | Generic differentiable implicit adjoint solve, existing AO Lagrangian derivative contraction | Method-specific DMRG/CC response equations not derived or connected |
| Dynamic correlation | PySCF spin-targeted CASSCF plus strongly contracted NEVPT2 | External FCI active solver; not native DMRG-NEVPT2 |
| Relativity/SOC | External spin-free X2C; native L.S and Hermitian state interaction | No ab initio SOC integral generation, two-electron SOC or nonadiabatic couplings |
| Periodic polarization | Dense periodic Ewald charge/dipole kernels and self-consistent variational QM-field callback | QM periodic dipole field not automatically supplied by an electronic backend; no Thole damping/PME/virial/exclusions |
| Metal potentials | Extended UHF label generation, chemical group holdouts, fixed smooth conservative charts | No chemical-wide transferable model; no spin-crossing surface or long-range residual baseline |
| Joint adaptation | Separate E/F candidate-error controller, state conditioning, order/rank/spatial/precision descriptors, transition-force-aware loss, group conformal reference fallback | Needs measured metal candidate labels, multiple calibration groups, fixed chart support and deployment audit |

## Native state and response

`orbital_stability(h,eri,result)` evaluates the real spin-conserving
orbital Hessian by differentiating occupied/virtual rotations. Negative
eigenvalues identify local instability in that subspace, not proof of all
possible instability. `state_specific_uhf` directly optimizes a supplied
S-orthonormal spin determinant and rejects excessive root loss; stationary
mode may converge to a saddle. Compare candidate states separately.

`response_gradient(E,r,x,R)` solves A^T z=E_x where A=r_x, then evaluates
E_R-z^T r_R. The residual must be stationary, square and differentiable;
gauge redundancies must be eliminated. This is a general adjoint algorithm,
not an automatic implementation of the DMRG-SCF coupled response.

## Native spin-targeted DMRG-SCF

For fixed nonnegative Ms, S^2-Ms(Ms+1)=S_-S_+ is positive semidefinite.
The MPS solver minimizes H+lambda S_-S_+ and verifies the unpenalized
state's spin expectation. This targets the highest-weight member of the
chosen multiplet. It is not an SU(2)-block-sparse DMRG implementation.
The orbital optimizer alternates MPS sweeps and fixed-RDM energy descent,
freezing redundant rotations and accepting only decreasing fixed-RDM
steps. The returned convergence flag is mandatory to check. Active spaces
are chosen by the caller and limited to eight spatial orbitals. Native
analytic DMRG-SCF gradients and dynamic correlation remain future work.

## External correlated and relativistic reference

```python
from tope.quantum.perc import multireference_energy
a=multireference_energy([3,1],[[0,0,0],[0,0,3.]],
     active=(2,(1,1)),basis="sto-3g",dynamic=True,scalar_x2c=True)
print(a["casscf"],a["nevpt2"],a["energy"],a["spin_squared"])
```

The external backend uses CASSCF/NEVPT2 with spin targeting, optionally
spin-free one-electron X2C. The model SOC routine needs user-supplied
angular momentum matrices or many-electron SOC elements. It does not
compute these from nuclear charges and wavefunctions.

## Periodic QM/MM polarization

Ewald real and reciprocal sums include regularized diagonal self terms and
the uniform background convention. A neutral total system and consistent
partition convention should be used for actual QM/MM. The dipole Hessian
is H=alpha^-1-T; the self-consistent condition is H mu=E_MM+E_QM.
The callback returns the electronic energy including QM/dipole interaction
and its variational field -dE_QM/dmu. The classical energy accounts for
MM/MM fixed charge energy and induced dipole cost once. A positive
definite H is required. Converge Ewald cutoffs, check image conventions and
audit the callback against finite differences. No polarization damping
or electronic dipole-embedding adapter is supplied.

## Training and adaptive policy

```bash
python benchmarks/perc_metal_pilot_data.py --isolated --extended --output pilot.jsonl
python benchmarks/perc_metal_train.py pilot.jsonl --isolated --checkpoint metal.pt --report train.json
python benchmarks/perc_metal_adaptive.py pilot.jsonl --isolated --checkpoint adaptive.pt --report adaptive.json
```

The pilot includes fixed-spin metal hydrides, fluorides and single-water
complexes. The reference generator now retries failed molecular SCF with
Newton and writes failure reports. Labels that fail are not fabricated.
Atomic subtraction uses neutral atom energies even for charged clusters;
do not interpret different charge states as a balanced redox reaction.
The family split is not a comprehensive leave-metal-out benchmark.

MetalAdaptivePotential jointly trains smooth order-2/3/4 charts and gate
derivatives. It evaluates all charts and reports an activity proxy, not
real speedup. For a measured candidate dataset use:
```bash
python benchmarks/perc_metal_adaptive.py candidates.jsonl --mode joint --isolated --checkpoint joint.pt --report joint.json
```
Each row includes z, positions, cells, charge, spin, reference, group,
split (train/calibration/test), descriptors Kx4 (order/rank/spatial/precision),
energies K, forces KxNx3, costs K; last candidate is the high-fidelity
reference, all in consistent units. With insufficient calibration groups
the policy forces reference rather than asserting a finite error bound.
Precision rounding is audit-only. No metal candidate reference corpus or
production acceleration claim is included.

## Validation

Run isolated tests through benchmarks/perc_cpu.py isolation or see the
perc-metal workflow. Initial earlier branch: 10/10 unit tests and 13/16
matched-reference SCF cases successful, largest successful energy error
1.77351466845721e-11 Ha. Three failed cases remain in the report. The
advanced tests are separate. Synthetic tests demonstrate equations and
numerical plumbing; they do not establish metal reaction accuracy or
transferability.
