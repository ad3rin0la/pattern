# Primary molecular benchmark: carbonic anhydrase

PERC's application benchmark is the enzymatic proton-transfer path from Ettenhuber et al., *Calculating the Energy Profile of an Enzymatic Reaction on a Quantum Computer*, JCTC 21 (2025), 3493–3503, DOI: [10.1021/acs.jctc.5c00022](https://doi.org/10.1021/acs.jctc.5c00022). The preprint is [arXiv:2408.11091v1](https://arxiv.org/abs/2408.11091v1). Retain archived Fe–S tests as regression tests, not the primary application/scalability target.

## Baseline and validation ladder

1. Reproduce the published ten-geometry, embedded CAS(6e,6o) CASCI curve using the authors' B3LYP/pcseg-1 projective embedding and active orbital definitions. First solve frame 5, followed by frames 0 and 8 (the paper's selected reactant, transition-state and product structures); frame 9 is the path endpoint, not the selected product benchmark.
2. For each independently reproduced FCIDUMP, run exact determinant-sector FCI projected to S=0 and native weighted C++ SU(2) tree DMRG with joint Schmidt/multiplet audits. Target absolute energy error <=1e-5 Ha and orbital occupation/pair-spin errors <=1e-4. Measure per-frame rank, coefficient counts, contraction jobs, timings and peak memory. These are solver tolerances, not accuracy of the embedding approximation.
3. Compare complete relative PES and barrier; require <=1 kcal/mol versus verified reference. Preserve orbital identities and align active subspaces across frames. A CASCI energy at a single geometry does not validate the PES.
4. Enlarge active space by selecting donor/acceptor, water relay, Zn–ligand and charge-transfer orbitals using occupation and entanglement criteria. CAS(8e,8o), CAS(12e,12o), etc. are candidate sizes, not published references. Benchmark against independent CASCI/DMRG at each size. CAS(6e,6o) FCI is small and not a scalability demonstration.
5. Later validate forces, dipoles, polarizability and response, conservative QM/MM forces, proton-transfer free energy and isotope effects. Those require new reference data and sampling, not merely the ten path structures. Zn(II) is nominally d10, so charge redistribution, proton transfer and coordination are more appropriate primary observables than Fe–S magnetic exchange.

## Executed results and prerequisites

`ca_geometry_results.json` contains actual geometry measurements and SHA256 hashes of the two user-supplied published XYZ files. The ten frames contain 4108 full-system atoms and 178 capped QM atoms, with a consistent 161-atom mapping and 17 hydrogen caps. Atom labels O142/H141/O159 are inferred from distances; verify electronic fragment assignment against the paper. The relay coordinate is a structural diagnostic, not an energy or a free-energy coordinate validated by the authors.

`ca_solver_smoke.json` is a **synthetic Hubbard dimer software control**, not an enzyme result. The native solver matched independent FCI. No carbonic anhydrase correlated energies, forces or PES have been generated. The SI files have no embedded integrals. PySCF and xTB are unavailable in the execution environment. B3LYP, projective embedding, localized active-space selection and embedding/MM offsets must be provided by a verified upstream quantum-chemistry workflow. Do not substitute EHT or invented integrals. The new runner does not implement projective embedding itself; it audits provided active-space Hamiltonians.

## Running the benchmark

Obtain the two SI XYZ files from the paper (or use the supplied copies):

```bash
python -m tope.quantum.perc.compression.benchmark_carbonic_anhydrase geometry ct5c00022_si_001.txt ct5c00022_si_002.txt --output ca_geometry.json
```

Create a JSON manifest based on `ca_manifest_example.json`. Fill each entry's real Hamiltonian path and hashes, geometry trajectory hash, active orbital definition (including charge/spin and localization), embedding method/basis, physical orbital centroids and separate energy offset. The offset must exclude terms already present in FCIDUMP's constant. A manifest proves the submitted provenance is documented, not that its chemistry matches the publication. Prioritize frame 5. The runner only accepts the baseline 6e/6o, MS2=0; larger active spaces require independent scalable reference solvers. Paths are relative to the manifest.

```bash
python -m tope.quantum.perc.compression.benchmark_carbonic_anhydrase solve ca_manifest.json --build --output ca_benchmark.json
```

The result saves completed/blocked frames incrementally and reports relative energies with a common reference minimum. Only 10 audited frames can set `complete_ten_frame_pes=true`; even then the original embedding must be independently reproduced. Existing Fe–S scripts remain unchanged. Full repository CI has not been run.
