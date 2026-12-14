# PERC-EN / ATG-CCANN

The bridge exposes two different operations: advisory rank selection and
physical variational coupling. Neither operation changes the finite-basis
PERC-EN acceptance tolerance.

## Interfaces

1. Construct the native joint EN Hamiltonian (ProductTerm inventory) and TT
   state with electron_nuclear / electron_nuclear_mpo.
2. Build ATGPhysicalCCANN with modal_width > 0 and a physical MessagePlan.
   ModalChannel(site, feature, terms, scale) maps a Hermitian expectation
   value to an invariant scalar input. Provide a bond_sites map; orbital
   and vibrational sites are not automatically physical atom indices.
3. CCANNFeedback(H, model, z, positions, masses, plan, channels, bond_sites)
   evaluates the native ATG model and ranks eligible bonds by residual
   tail times a bounded site-message factor. Pass it as rank_refiner= to
   ReuseAdaptiveEN.run. A rejected step stays rejected; subsequent retries
   use the original all-eligible enrichment. No learned operator replaces H.
4. For bidirectional physical coupling, use report, modal = feedback.report(psi0).
   Supply FieldChannel((cell, K_index, rank_index), terms) in the common
   ATG latent chart. The operator terms must be Hermitian, in eV per unit
   field, and physically calibrated by the caller.
5. field = VariationalENField(H, report, plan, field_channels)
   freezes geometry, metric, edge weights, baseline source and gates.
   The source is then updated by live quantum expectations.
   CoupledCCANNEN(field, observables, controls).run(psi0, t_end, dt,
   rank_refiner=feedback) advances quantum and stationary fields together.
   Do not recompute the physical chart during this run: the certificate
   does not cover arbitrary state-dependent neural network parameters.
   The optional advisory model can be reevaluated, but only its ranking
   affects refinement.

## Model and certificate

Let X_i be the gated Hermitian coupling operators and K the native
positive ATG sheaf stiffness, with K >= m I. The energy is

    E(psi,x)=<H0> + x^T K x/2 - b^T x + sum_i x_i <X_i> + extra.

The stationary field solves K x=b-q(psi), q_i=<X_i>. This is the same
quadratic chart as the ATG report, with quantum feedback added to its
source. Do not add report["energy"] or report["sheaf_energy"] again.

After eliminating x, the quantum Hamiltonian is H(psi)=H0+sum_i x_i X_i.
For normalized states its operator Lipschitz constant is bounded by
L_H=2 C^2/m, C^2=sum_i ||X_i||^2 (the code uses product-term norm bounds).
A field solve with residual r has Hamiltonian error eta<=C||r||/m
and stationary energy error <=||r||^2/(2m).

For a step h freeze H at the accepted state and propagate it with the
existing PERC-EN certified TT polynomial. If M bounds
||(H_frozen-E)psi||, the exact frozen solution has displacement after s
bounded by s M/hbar after aligning its scalar phase. Expectations are
phase invariant. Duhamel and Gronwall give the conservative recurrence

    e_next <= exp(L_H*h/hbar) * (
      e_prev + h*eta/hbar + L_H*h*h*M/(2*hbar*hbar)
    ) + e_TT.

M is bounded by the compressed action norm plus the action certificate.
The code separately records TT defect, field defect, field residual, energy
drift and observable bounds. Step size/ranks adapt to the accumulated
certificate. The fixed-chart model conserves the eliminated variational
energy in exact evolution; numerical drift is audited with the field
solve energy error included. No global minimum or general nonadiabatic
branching claim follows.

## Reproduce

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -o addopts='' -q tests/test_perc_en_ccann.py

Local standalone validation used the existing PERC EN modules and a
source extract of the native ATG stationary sheaf functions. A deterministic
18-dimensional two-mode model, 2 fs, 8 accepted steps, gave final state
error 8.652235946591122e-6 versus a certificate 5.128473333146952e-4;
field residual 6.206335383118183e-17, max energy drift
9.669628570074806e-8 eV, field change norm 0.0013544687222693315.
The local adapter test used a protocol double. The repository tests also
exercise the actual ATGPhysicalCCANN forward path, independent dense
nonlinear ODE, invalid adviser fallback and zero coupling gates.
Full repository CI has not been run locally.

## Limitations

Experimental fixed-chart, finite-dimensional model; not fitted molecular
CCANN, not ab initio enzyme validation or moving-geometry QM/MM.
No guarantee of acceleration: repeated field solves/MPO construction,
conservative Gronwall growth and first-order field freezing can be costly.
The native quantum state certificate excludes roundoff, basis, model and
embedding fidelity errors. Future: calibrated field operators, conservative
geometry derivatives, coupled implicit midpoint/high-order integration,
adjoint goal-oriented rank selection, cached MPO channels, distributed
observable-local stability and molecular comparisons.
