# PERC native quantum extensions

These reference components extend the native molecular integrals and physical
CCANN without requiring PySCF, PennyLane or block2. The algorithms are
experimental, not a validated production engine.

| API | Implementation | Limits |
| --- | --- | --- |
| molecular_rks | Restricted Kohn–Sham with Dirac LDA exchange and optional PZ81 correlation | Uniform midpoint or caller grid; refine grid; no GGA, hybrids or DFT gradients |
| rhf_analytic_forces | Gaussian-center differentiation, ERI and attraction derivatives, energy-weighted density (Pulay), nuclear and fixed-MM force | Reference O(N^4) contractions; no learned/polarizable force or DFT derivative |
| molecular_terms, ao_to_mo | Orthogonal MO integrals to Jordan–Wigner product-operator Hamiltonian | Not compressed MPO; real spatial integrals |
| sector_dmrg | Matrix-free local Lanczos and exact N-alpha/N-beta sector block SVD | Real CPU; Sz not total-spin SU(2); local tensor and product-term costs; no production scaling claim |
| reduced_density_matrices | One- and two-body spin-orbital RDMs via MPS contractions | Explicit output O(N^4), capped size |
| polarizable_rhf | Self-consistent electronic density and induced isotropic dipoles, common variational energy | Undamped point dipoles, instability rejection; fixed MM-MM energy omitted; no analytic polarization forces |
| DiabaticCCANN | Real symmetric multi-state energy heads, eigenspectrum and adiabatic gradient | Untrained; state and coupling labels needed; degeneracy rejection; no surface hopping |

## Examples

```python
from tope.quantum.perc import (
    molecular_rks, molecular_integrals, molecular_rhf, rhf_analytic_forces,
    ao_to_mo, molecular_terms, sector_dmrg, reduced_density_matrices,
    polarizable_rhf
)
z=[1,1]
R=[[0.,0.,0.],[0.,0.,1.4]]  # bohr
ks=molecular_rks(z,R)
hf,forces,mm_forces=rhf_analytic_forces(z,R)
ints=molecular_integrals(z,R)
h,g=ao_to_mo(ints.core,ints.eri,hf.orbitals)
e,psi,history=sector_dmrg(molecular_terms(h,g),[1,1,0,0])
gamma,Gamma=reduced_density_matrices(psi)
correlated_total=e+ints.constant
energy,scf,dipoles,residual=polarizable_rhf(z,R,[[3.,0.,0.]],[.5])
```

Integrals, HF/RKS, polarizable embedding and correlated energies use atomic
units. DiabaticCCANN inherits PhysicalCCANN's angstrom/eV training convention.
For MPS, spin orbitals are alpha,beta interleaved. RDM definitions are
gamma[p,q]=<a†p aq>, Gamma[p,q,r,s]=<a†p a†q as ar>. Add the nuclear constant
once to the electronic energy. The symmetry sector is specified by initial
occupations; the Hamiltonian must preserve both particle counts. Energy
convergence is not proof of global convergence. A genuine production DMRG
needs compressed MPOs, environment caching, symmetry-block sparse storage,
discarded-weight/residual diagnostics and independent large-active-space
benchmarking.

Polarization minimizes E_RHF(P) + mu^T H mu/2 - mu^T E(P); electronic
dipole coupling enters the core exactly once. Only stable positive-definite
polarization Hessians are accepted. Permanent MM charge-pair energy is
not included; external classical force-field terms must be added separately.
Analytic fixed-charge RHF forces are not valid for this polarizable model.
Diabatic state basis and target labels must be chemically consistent;
independent symmetric heads cannot be inferred uniquely from scalar
adiabatic energies.

Tests: python -m pytest -o addopts='' tests/test_perc_quantum_extensions.py
Reference cases: LDA derivative/grid convergence, RHF forces vs central
differences including MM reaction force, H2 correlated energy and RDM
contraction, variational induced-dipole energy and catastrophe detection,
and diabatic gradient agreement. These tests were authored but have not
been executed in the chat runtime.
