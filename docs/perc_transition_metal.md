# PERC transition-metal electronic chemistry (experimental)

Development branch: native unrestricted Hartree–Fock and AO Lagrangian
derivative contraction, optional PySCF reference methods, additive QM/MM
boundary assembly, and grouped PhysicalCCANN training. This is a staged
implementation, not a validated transition-metal or periodic MD engine.

## Electronic structure and spin

Use custom all-electron Cartesian basis shells from local Basis Set Exchange
JSON for native metal calculations. Built-in STO-3G remains H–Ne. The native
solver accepts exact dense ERIs or the existing compressed Coulomb operator.
Six Cartesian d functions span a different space than five spherical d
functions; compare identical representations. PySCF provides spherical
basis, ECP and open-shell reference methods, not a native ECP implementation.

```python
from tope.quantum.perc import reference_energy, nuclear_gradient
z=[26,1]
R=[[0.,0.,0.],[0.,0.,3.0]]  # bohr
r=reference_energy(z,R,spin=5,basis="def2-svp",method="uhf",gradient=True)
print(r.energy,r.spin_squared,r.gradient)
# spin is N_alpha-N_beta, not multiplicity; multiplicity=spin+1
# only for a spin-pure highest-weight state.
```

Native UHF: F_alpha=h+J[P_alpha+P_beta]-K[P_alpha]; beta analogous.
Report both densities, occupations, orbital eigenvalues, SCF residual and
determinant S^2. Multiple initial guesses, stability analysis, spin
contamination and orbital/root tracking are necessary; SCF convergence is
not a ground-state guarantee. The optional reference adapter exposes
RHF/UHF/ROHF, UMP2/UCCSD/CCSD, CASCI and CASSCF. Explicit active spaces and
ordered active orbitals must be chosen by the caller. Strongly correlated
d-shell systems require metal d, ligand donor/acceptor and sometimes
double-shell orbitals, dynamic correlation and spin-adapted states.
Spin-orbit, relativistic Hamiltonians, spin-adapted DMRG and multistate
nonadiabatic coupling are not implemented here.

## Forces

Native UHF analytic derivatives use the exact AO derivative contraction,
including overlap/Pulay and fixed-charge MM reaction forces. The general
lagrangian_forces API contracts relaxed one-body, two-body and energy-weighted
overlap coefficients for an arbitrary stationary electronic Lagrangian.
It does NOT solve method-specific coupled-perturbed or Z-vector equations.
Existing RHF path is unchanged. The UHF derivative implementation is dense
and reference Python, not compressed C++.

The optional reference adapter calls method-specific PySCF analytic nuclear
gradient implementations where supported for isolated systems; it rejects
embedded analytic requests. nuclear_gradient differentiates any converged
scalar energy callback with two central-difference step sizes and Richardson
error estimate. Basis motion is included by recomputation. Ensure state
continuity and consistent active spaces at displaced geometries; refinement
cannot detect root switches. Embedded correlated forces remain numerical;
no analytic correlated periodic gradient support.

## QM/MM

additive_energy uses E_QM(embedded)+E_MM_remainder, with explicit ownership:
the QM term owns QM internal and QM/MM Coulomb; the user-supplied classical
term owns MM/MM, cross bonded and dispersion/LJ terms without double
counting. LinkAtom uses a fixed affine fraction and supports chain-rule
projection. Charge redistribution must conserve charge; no automatic
force-field parameterization. For periodic embedding, reference_energy
can call PySCF's periodic QM/MM Ewald interface for mean-field methods,
requiring a neutral cell, consistently unwrapped coordinates and explicit
convergence of real-space cutoffs and QM multipole approximation. The
classical remainder must implement compatible Ewald/PME, exclusions and
boundary conventions. Periodic adapter and cutoffs require independent
validation; correlated periodic embedding is rejected. Polarization,
periodic virials, adaptive QM region switching and automated MM engine
integration are not supplied by this extension.

## Potential training

PhysicalCCANN already accepts charge, spin and fidelity; the training script
constructs cutoff cliques up to selected order, optimizes energy and
conservative forces, selects on validation and evaluates a disjoint test
split. JSONL records: id, group, split (train/validation/test), z, positions
(angstrom), energy (eV), forces (eV/angstrom), charge, spin (2 Ms), reference.
Group by chemical family, not random conformer; use consistent energy
references. For transfer beyond finite clusters use an explicit physics
baseline for long-range, electrostatics and dispersion, and train residuals
rather than expect a local model to learn charge separation. That baseline
and production OOD gating are still open. No transferable fitted weights
or numerical transfer claims accompany this branch.

```bash
pip install pyscf
python benchmarks/perc_metal_pilot_data.py --isolated --output pilot.jsonl
python benchmarks/perc_metal_train.py pilot.jsonl --isolated --epochs 50 \
  --checkpoint metal.pt --report metal-train.json
python benchmarks/perc_metal_accuracy.py --isolated --output metal-accuracy.json
```

The pilot is five small diatomic families, not a chemistry-wide dataset.
The independent parity benchmark uses identical PySCF AO integrals and
initial densities, comparing native UHF energies, S^2, residual, and warm
SCF time across basis sizes. This tests solver algebra, not native integral
accuracy or end-to-end performance. Failures are recorded. Report hardware,
thread count, basis size, compression error, wall clock and peak memory in
end-to-end scaling studies, separating integral, SCF, correlation, gradient
and inference costs.

## Independent chemical accuracy plan

Use published geometries, spin and charge conventions and reaction definitions.
Keep these out of training and hyperparameter selection. Score each dataset
with perc_metal_score.py once reference manifests and predictions exist.

| Suite | Target |
| --- | --- |
| [SSE17](https://doi.org/10.1039/D4SC05471G) | Experimental-reference spin-state gaps |
| [ROST61](https://doi.org/10.1021/acs.jctc.1c00659) | Open-shell reaction energetics |
| [MOR41](https://pubs.acs.org/doi/10.1021/acs.jctc.8b00406) | Closed-shell reaction energetics |
| [MOBH35](https://chemrxiv.org/engage/chemrxiv/article-details/60c741269abda281b8f8be1d) | Metal-organic barriers; use corrected reference values |
| [MME55](https://pubs.acs.org/jctcce/article/19/22/8365/325224/Benchmarking-Density-Functional-Theory-Methods-for) | Metalloenzyme reactions |
| [tmQM](https://github.com/uiocompcat/tmQM) | Large metal-complex chemical coverage; generate consistent off-equilibrium forces |

Record MAE, RMSE, worst case and failure coverage; additionally spin ordering,
force RMSE, force/energy consistency, bond dissociation and metal-ligand
geometry. For QM/MM, compare matched force fields with independent reference
programs, enlarge clusters/cells, converge Ewald cutoffs, check translation
invariance and NVE energy drift. For trained models hold out metal, oxidation
state, spin and ligand scaffold families, reporting in-domain and OOD errors
separately. These suites are proposed evaluation targets, not completed runs.

## Advanced development

See [advanced metal methods](perc_metal_advanced.md) for state-specific orbital optimization, spin-targeted DMRG-SCF, adjoint response, NEVPT2, scalar X2C, Ewald polarization and adaptive training.
