# PERC carbonic anhydrase benchmark preparation

Status: independent synthetic numerical controls completed; native enzyme benchmark not executed. No GitHub changes made. No published geometry or Hamiltonian data are included.

## Source
Ettenhuber et al., JCTC 2025, DOI 10.1021/acs.jctc.5c00022; arXiv:2408.11091v1.
The ACS supplementary TXT downloads (001 full protein, 002 capped QM models, inferred from listed order) could not be retrieved in the execution environment. Obtain both files and the companion description (004 if numbered in listed order); verify their contents rather than assuming charge or atom identities.

## Reproduce the synthetic control
Requires Python, NumPy, SciPy. From this folder run `python control.py` and `python fit_control.py`. Results are model Hamiltonian calculations, not enzyme predictions or PERC solver runs. The rank audit uses compressed exact wavefunctions, not variational DMRG; cap reductions are not speedups. The polynomial fit is a synthetic conservative scalar model, not a trained PERC potential.

## Validate the source geometries
`python validate_xyz.py ct5c00022_si_001.txt ct5c00022_si_002.txt`
The validator assumes 10 frames in each file, with consistent atom ordering within each trajectory. Confirm units, charges, atom identity, caps and fragment membership against the accompanying description.

## Prepare the reference Hamiltonians (not implemented in this package)
Use the published restricted B3LYP/pcseg-1 projective wf-in-DFT protocol, IBO localization/assignment and MP2 FNO selection. Retain the transition-state-defined fragment and frozen occupied contributions. Export one restricted FCIDUMP per image with documented constant/offset convention and an adjacent `00.positions.npy` (matching each FCIDUMP stem) containing active orbital centroids in a consistent physical coordinate frame. Save the DFT subtraction, MM full and region energies, and embedding correction separately; avoid double counting constants. Match the published CASCI relative energies before claiming reproduction. Do not substitute point-charge embedding and call it equivalent.

## Native PERC harness (prepared, not executed)
Use Pattern branch `feat/perc-geometric-correlation-compression`, PySCF, torch, NumPy, a C++17 compiler, and BLAS. Run with Pattern installed or its checkout on PYTHONPATH. The complementary backend requires the LP64 grouped CBLAS symbol unless explicit fallback is enabled; alternative recursive solver uses native Wigner contractions. Example:

```
python native_benchmark.py synthetic_fcidump --provenance synthetic --engine recursive --output native_control.json
python native_benchmark.py enzyme_fcidump --provenance enzyme --engine complementary --output native_ca.json
```

The harness tests fixed chain, balanced and adaptive trees at multiple caps, compares to independent singlet FCI when feasible, and records failures. It has been syntax checked only. A result without independent exact reference is not a verified exact ground-state result. Large active-space scaling, embedding forces, field response, learned enzyme potential, and catalytic free energy remain open. For reliable gradients, account for orbital/embedding response and basis/Pulay terms. Finite differences of independently rebuilt embedded energies are the initial reference. Sampling and nuclear quantum effects are separate tasks.
