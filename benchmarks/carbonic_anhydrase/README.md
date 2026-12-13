# Carbonic anhydrase PERC benchmark: geometry-based execution

Source: Ettenhuber et al., arXiv:2408.11091v1 / DOI 10.1021/acs.jctc.5c00022. The two user-supplied XYZ trajectories are the source of all coordinate calculations. Exact SHA-256 digests are in geometry_metadata.json. Atom indices are one-based. Files are kept separate from the previous synthetic Hubbard control.

## Executed
- geometry.py: validated all ten frames, exact mapping of 161 atoms and identification of 17 hydrogen caps; cap-parent candidates are nearest mapped heavy atoms, not validated link topology. Computed three proton coordinates and five Zn distances.
- eht.py: RDKit extended Hückel (YAeHMOP) one-electron diagnostic on every 178-atom capped geometry, inferred charge +1 (Zn2+ and one carboxylate; confirm with authors). 418 valence orbitals and 472 model electrons. Matrices are symmetrized from triangular output; generalized eigenvalues agree with library spectrum. **EHT gives an implausible Zn Mulliken charge near +10.7 e; it is not a credible physical Zn charge or enzyme PES.** Raw matrices and charge data are retained for reproducibility only. No EHT band energy is reported as a reaction energy.
- rank_audit.py: SVD of the ten-frame coordinate displacement snapshots and of orthogonalized EHT Hamiltonian differences in nominal AO ordering. These are snapshot ranks, not DMRG multiplet ranks, not out-of-sample tests, and not native PERC. No orbital parallel transport. No performance advantage inferred.

## Not executed / outstanding
PySCF, xTB and a local Pattern checkout are unavailable; network access to package repositories and GitHub failed. The supplementary XYZ files do not include embedded active-space integrals, MM energies, or force labels. Neither the paper's CASCI energy curve nor native PERC DMRG has been reproduced. No correlated analytic force, potential fit, free-energy or isotope result exists. The 10 path geometries cannot independently support a transferable potential or equilibrium sampling.

`prepare_dft.py` is an unexecuted starting point for the B3LYP/pcseg-1 calculation and IBO selection. It is NOT a complete reproduction of projective embedding; the embedding energy constants, fragment HF, MP2 FNO, orbital tracking, active-space FCIDUMP export and ONIOM corrections still require implementation/verification. Proposed focus O159/H141/H160 is inferred from the relay topology; compare original Figure 3 and transition-state IBO assignment before treating it as identical to the authors' fragment. Confirm total charge and spin. `native_benchmark.py` is the previously prepared unexecuted FCIDUMP solver harness for the Pattern feature branch, not a DFT driver.

Run geometry and diagnostics:
```
python geometry.py ct5c00022_si_001.txt ct5c00022_si_002.txt
OPENBLAS_NUM_THREADS=1 python eht.py ct5c00022_si_002.txt
OPENBLAS_NUM_THREADS=1 python rank_audit.py ct5c00022_si_001.txt ct5c00022_si_002.txt
```
Requirements: numpy scipy rdkit. Unexecuted DFT prerequisite (PySCF and pcseg-1 basis for Zn required):
```
python prepare_dft.py ct5c00022_si_002.txt --charge 1 --focus 159 141 160 --frames 5 0 9
```
Once genuinely embedded FCIDUMP files and physical orbital centroids are available, use the native benchmark harness in the consolidated Pattern environment. Do not pass EHT matrices as correlated FCIDUMP reference data.

## Data access and redistribution

The ACS supplementary coordinate files are available free of charge from the article DOI and the two links below. A file-specific redistribution license could not be established; the originals are not committed and are not covered by Pattern's MIT software license. Download them from the publisher, verify the SHA-256 hashes in `geometry_metadata.json`, and pass the paths to the scripts above. The original NPZ diagnostics embed those coordinates; they are also excluded. Regenerate them with `eht.py`. `source_artifact_checksums.json` records the original archived file sizes and hashes (regenerated NPZ serialization may differ). Derived numerical CSV and JSON diagnostics and preparation scripts are committed. The EHT outputs are not physical reference energies, and the legacy native harness is superseded for the primary benchmark by `tope.quantum.perc.compression.benchmark_carbonic_anhydrase`.

- Full system: https://pubs.acs.org/jctcce/article-supplement/3693090/txt/ct5c00022_si_001/
- Capped QM region: https://pubs.acs.org/jctcce/article-supplement/3693090/txt/ct5c00022_si_002/

Primary application benchmark: carbonic anhydrase. Fe2S2 remains an electronic solver regression benchmark. Keep synthetic controls separate from enzyme results.
