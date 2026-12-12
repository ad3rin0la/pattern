# PERC physical rank determination and reference datasets

## Reproduce

```bash
python benchmarks/perc_physical_rank.py --output physical-rank.json --jets-output physical-response-jets.jsonl
python benchmarks/perc_reference_manifest.py --manifest benchmarks/data/perc_physical_reference_manifest.json --output physical-references.jsonl --failures physical-reference-failures.json
```

The measured rank pilot uses exact FCI within STO-3G for six hydrogen sites at
0.9, 1.6, and 2.5 angstrom spacing. Spin-summed charge occupation and longitudinal
spin cumulants are computed in a fixed Lowdin-orthogonalized AO frame using
determinant probabilities. These are basis-dependent observables, not all
quantum correlation tensors or entanglement. At absolute coefficient L1
tolerance 1e-3 the smallest tested caps were:

| observable/order | 0.9 | 1.6 | 2.5 |
|---|---:|---:|---:|
| charge 2 | 8 | 8 | 8 |
| charge 3 | 8 | 8 | 1 |
| charge 4 | 16 | 16 | 1 |
| charge 5 | 1 | 1 | 1 |
| charge 6 | 1 | 1 | 1 |
| spin 2 | 8 | 8 | 8 |
| spin 3 | 1 | 1 | 1 |
| spin 4 | 16 | 16 | 16 |
| spin 5 | 1 | 1 | 1 |
| spin 6 | 1 | 1 | 16 |

Four-H2 full-parent-basis counterpoise RHF/MP2 jets independently test
energy, coefficient force, and finite-field responses through fourth
energy derivative. At budgets 1e-5 eV, 1e-4 eV/angstrom and 1e-5 eV
for field-scaled response, separate component TT ranks were 4,4,8
for orders 2,3,4; shared bases required caps 8,8,8. Responses are
scaled by (0.02 atomic-unit field)^j/j!, not compared in mixed units.
Finite difference steps are 0.003 angstrom and 0.01 atomic-unit field.
Reference derivative step convergence has not been established. The
symmetrized zero-repeated-index dense tensor may inflate the apparent
required rank; caps are not necessarily minimum mathematical bond ranks.
Do not use these pilot values as universal PERC parameters.

Runs 48911763559 and 48912040054 passed; extended manifest run
48912195708 completed 16/16 records. Prior uncorrected reference data:
run 48910853299 (40 records, 844 coefficients); its global model had
worse held-out E/F than the local model. These new ranks measure
representation error, not improved trained model prediction accuracy.

## Electronic reference methods

`counterpoise_reference.py` solves every fragment subset in the full
parent basis with ghost atoms. Finite-difference coefficient forces
include the moving ghost centers. Method selection is explicit:
RHF, MP2, CCSD, CCSD(T), CASSCF, NEVPT2, DMRG-SCF, DMRG-NEVPT2.
Closed-shell MP2/CCSD pilot; open-shell subset charges and spins and
active orbitals must be supplied explicitly, including state consistency.
DMRG requires separately installed PySCF dmrgscf and Block2.
No silent substitution of FCI for DMRG.
`benchmarks/data/perc_dmrg_reference_manifest.json` specifies a separate
test using bond cap 64. First DMRG workflow failed; corrected runtime
configuration is being tested. Use per-process scratch.

`periodic_reference.py` provides independent PySCF RHF/PBE, Gamma or
k-mesh, with explicit basis, pseudo, precision and mesh and fully
re-solved finite-difference nuclear forces. No analytic stress or
periodic correlated reference asserted. The dataset is a tiny pilot,
not converged condensed-phase chemistry. The 16-record manifest
covers water trimers, sodium/chloride/water, zinc/water, stretched H2,
periodic H2 and periodic water. Chemical high-level records are energy
only; selected periodic H2 records include force jets.

`fragment_learning.py` trains each labelled coefficient derivative
against its own force jet with default weight 0.25, in addition to total
energy/force and coefficient energies. Cost grows with explicit
coefficient count. New held-out predictive improvement is not established.

## Reciprocal-space many-body residual

`ReciprocalManyBody` contracts momentum-conserving Fourier tuples of
orders 2--8. Subset dynamic programming computes the distinct-site
symmetrized contraction without enumerating N^k atom tuples. Integer
reciprocal vectors and sum G=0 enforce lattice wrapping and translation
invariance including triclinic cells. Complexity O(M N k 2^k) for M
fixed Fourier terms; Python implementation, no FFT or PME scaling claim.
Use `fit_reciprocal_modes` to fit coefficients to matched residual
E/F data and test mode caps on an independent validation set. Fixed
mode sets preserve conservative derivatives; no hard switching in MD.
This is a finite-cell Fourier ansatz, not an analytic Ewald splitting
of arbitrary infinite-lattice many-body kernels.

## Rank audit and production model

`audit_jet_ranks` measures per-component TT ranks. `shared_jet_rank`
uses a shared tolerance-normalized TT with a final output-mode axis.
Both audit absolute componentwise residual L1 contraction bounds.
A shared snapshot tensor does not guarantee conservative force/response
derivatives across geometry. Use fixed differentiable energy charts and
independent force and response audits for production, as in
`AdaptiveGlobalRange`. Recommended pilot search starts at shared cap 8
and spin/correlation cap 16, with promotion or exact fallback.
