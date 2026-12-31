"""
Topological dynamics scaffolding.

Two pieces live here:

* ``nma`` — Anisotropic-ENM normal-mode analysis. Stateless,
  deterministic, numpy/scipy. Gives mode-projected dynamics and a
  harmonic ensemble sampler without committing to an integrator.

* ``free_energy`` — Free-energy predictors (ΔG_unfold, ΔG‡) composed
  from existing ToPE primitives where possible and from explicit
  stubs where not. Built to drop straight into
  ``ThermalCompositeScorer`` as ``delta_g_unfold`` / ``ea`` callables.

This module deliberately does *not* implement a trajectory integrator
on top of the sheaf Laplacian — see the design note in the engineering
discussion: cochain amplitudes vs. atomic positions need disambiguation
before that gets written.
"""

from perc.tope.dynamics.nma import (
    NMAConfig,
    NormalModeAnalysis,
    build_anm_hessian,
    propagate_mode,
    sample_harmonic_ensemble,
    thermal_msf,
)
from perc.tope.dynamics.free_energy import (
    FreeEnergyConfig,
    predict_delta_g_unfold,
    predict_delta_g_dagger,
    delta_delta_g_unfold,
    DeltaGUnfoldStub,
    DeltaGDaggerStub,
)
from perc.tope.dynamics.calibration import (
    CalibrationResult,
    HeldOutResult,
    ProteinSpectrum,
    StiffnessFn,
    StiffnessProbe,
    compute_spectrum,
    fit_gamma_calibration,
    held_out_drift,
    make_uniform_stiffness_fn,
    probe_stiffness_distribution,
    uniform_stiffness,
)
from perc.tope.dynamics.bridges import (
    BridgeReport,
    compare_bridges,
    diagonal_spd_bridge,
    format_comparison_table,
    select_best_bridge,
    trace_bond_directed_bridge,
    trace_isotropic_bridge,
)
from perc.tope.dynamics.spd import (
    LogEuclideanContact,
    isotropic_contact_tensors,
    path_laplacian,
    gaussian_chain_covariance,
    relative_entropy_spd,
    log_det_ratio_from_eigvals,
    gaussian_entropy_change_from_hessians,
    gaussian_entropy_change_basis_free,
    gaussian_entropy_change_shape_and_offset,
    gaussian_entropy_change_shape_invariant,
    basis_coupling_residual,
    per_mode_entropy_change,
)

__all__ = [
    "NMAConfig",
    "NormalModeAnalysis",
    "build_anm_hessian",
    "propagate_mode",
    "sample_harmonic_ensemble",
    "thermal_msf",
    "FreeEnergyConfig",
    "predict_delta_g_unfold",
    "predict_delta_g_dagger",
    "delta_delta_g_unfold",
    "DeltaGUnfoldStub",
    "DeltaGDaggerStub",
    # SPD-manifold primitives
    "LogEuclideanContact",
    "isotropic_contact_tensors",
    "path_laplacian",
    "gaussian_chain_covariance",
    "relative_entropy_spd",
    "log_det_ratio_from_eigvals",
    "gaussian_entropy_change_from_hessians",
    "gaussian_entropy_change_basis_free",
    "gaussian_entropy_change_shape_and_offset",
    "gaussian_entropy_change_shape_invariant",
    "basis_coupling_residual",
    "per_mode_entropy_change",
    # γ calibration
    "CalibrationResult",
    "HeldOutResult",
    "ProteinSpectrum",
    "StiffnessFn",
    "StiffnessProbe",
    "compute_spectrum",
    "fit_gamma_calibration",
    "held_out_drift",
    "make_uniform_stiffness_fn",
    "probe_stiffness_distribution",
    "uniform_stiffness",
    # SheafENM → ANM bridges
    "BridgeReport",
    "compare_bridges",
    "diagonal_spd_bridge",
    "format_comparison_table",
    "select_best_bridge",
    "trace_bond_directed_bridge",
    "trace_isotropic_bridge",
]
