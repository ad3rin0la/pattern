"""PERC: Persistent Energetic Response Complex."""

from .complex import Coupling, PERC, binary_couplings, screened_coulomb
from .response import coherent_power, dyson, oscillator, walk_orders
from .layers import QCCANN, mix_tones, push_forward

__all__ = [
    "Coupling", "PERC", "binary_couplings", "screened_coulomb", "coherent_power",
    "dyson", "oscillator", "walk_orders", "QCCANN", "mix_tones", "push_forward",
]

from .electronic import SCFResult, rhf, point_charge_nuclear_energy
from .mps_solver import ProductTerm, two_site_dmrg, fermion_string
from .reactive import ReactiveHamiltonian, HigherOrderEmbedding
from .foundation import PhysicalCell, PhysicalCCANN, pair_candidates

__all__ += ["SCFResult", "rhf", "point_charge_nuclear_energy", "ProductTerm", "two_site_dmrg", "fermion_string", "ReactiveHamiltonian", "HigherOrderEmbedding", "PhysicalCell", "PhysicalCCANN", "pair_candidates"]

from .integrals import (Shell, GaussianAO, MolecularIntegrals, BOHR_PER_ANGSTROM,
                        boys, sto3g, shells_from_bse, molecular_integrals,
                        molecular_rhf, finite_difference_forces)
__all__ += ["Shell", "GaussianAO", "MolecularIntegrals", "BOHR_PER_ANGSTROM", "boys", "sto3g", "shells_from_bse", "molecular_integrals", "molecular_rhf", "finite_difference_forces"]

from .dft import rks, molecular_rks, lda_xc, box_grid, ao_values
from .gradients import rhf_analytic_forces
from .correlated import molecular_terms, ao_to_mo, sector_dmrg, reduced_density_matrices
from .embedding import polarizable_rhf, field_integrals
from .diabatic import DiabaticCCANN
__all__ += ["rks", "molecular_rks", "lda_xc", "box_grid", "ao_values", "rhf_analytic_forces", "molecular_terms", "ao_to_mo", "sector_dmrg", "reduced_density_matrices", "polarizable_rhf", "field_integrals", "DiabaticCCANN"]

from .electronic_cochains import electronic_cochains, cell_cochains
from .multimodal_encoder import MultimodalEncoder, candidate_cells
from .modality_fusion import TensorModalFusion
from .adaptive_modal_rank import ModalRankController
from .multimodal_resolution import ModalResolution
from .multifidelity_potential import MultimodalPERC
from .pareto_training import train_multimodal
__all__ += ["electronic_cochains", "cell_cochains", "MultimodalEncoder", "candidate_cells",
            "TensorModalFusion", "ModalRankController", "ModalResolution", "MultimodalPERC", "train_multimodal"]

from .modality_fusion import CrossModalCCANN
from .multimodal_resolution import (MultimodalCandidateScores, modal_candidate_jet,
                                   calibrated_modal_margin, modal_physical_policy)
__all__ += ["CrossModalCCANN", "MultimodalCandidateScores", "modal_candidate_jet",
            "calibrated_modal_margin", "modal_physical_policy"]

from .global_complex import GlobalComplex, Cluster
from .global_tensor_operators import (HierarchicalOperator, GlobalPairEnergy,
    hierarchical_channels, tt_distinct_contract, tucker_contract, tucker_distinct_contract)
from .global_manybody import global_channels, fragment_increments
from .global_cumulants import connected_cumulant, mobius_increments, reconstruct
from .hierarchical_incidence import HierarchicalIncidence, hasse_edges
from .hierarchical_response import HierarchicalResponse, nonlinear_response, aggregation, spring_stiffness
from .nonlocal_modal_fusion import GlobalManyBodyFusion
from .adaptive_range import GlobalChart, AdaptiveGlobalRange, calibrate_global_margin
from .global_error_audit import GlobalTolerance, GlobalAudit, global_audit
from .solver import PERCSolver, SolverResult, solve
__all__ += ["GlobalComplex","Cluster","HierarchicalOperator","GlobalPairEnergy","hierarchical_channels",
            "tt_distinct_contract","tucker_contract","tucker_distinct_contract","global_channels","fragment_increments",
            "connected_cumulant","mobius_increments","reconstruct","HierarchicalIncidence","hasse_edges",
            "HierarchicalResponse","nonlinear_response","aggregation","spring_stiffness","GlobalManyBodyFusion",
            "GlobalChart","AdaptiveGlobalRange","calibrate_global_margin","GlobalTolerance","GlobalAudit","global_audit",
            "PERCSolver","SolverResult","solve"]

from .periodic_manybody import periodic_image_energy, torus_spread, axilrod_teller_kernel
from .general_manybody_tensor import TensorFit, fit_tensor, refine_tensor, sparse_exact_contract
from .fragment_learning import FragmentManyBody, train_fragments
__all__ += ["periodic_image_energy","torus_spread","axilrod_teller_kernel","TensorFit",
            "fit_tensor","refine_tensor","sparse_exact_contract","FragmentManyBody","train_fragments"]

from .general_manybody_tensor import GeneralTensorEnergy
__all__ += ["GeneralTensorEnergy"]

from .counterpoise_reference import counterpoise_expansion, counterpoise_jets, block2_factory
from .response_rank import audit_jet_ranks, shared_jet_rank, correlation_ranks
from .periodic_reference import periodic_reference, periodic_jet
from .reciprocal_manybody import ReciprocalManyBody, fit_reciprocal_modes, distinct_mode_product
__all__ += ["counterpoise_expansion","counterpoise_jets","block2_factory",
            "audit_jet_ranks","shared_jet_rank","correlation_ranks","periodic_reference","periodic_jet",
            "ReciprocalManyBody","fit_reciprocal_modes","distinct_mode_product"]

from .observable_potential import ObservablePERC, ObservableResolution
from .observable_training import train_observables, select_caps
__all__ += ["ObservablePERC","ObservableResolution","train_observables","select_caps"]

from .observable_training import load_observable_checkpoint, audit_observable_configuration
__all__ += ['load_observable_checkpoint','audit_observable_configuration']

from .observable_calibration import ObservableCalibration, calibrate_observables, choose_observable_chart
__all__ += ['ObservableCalibration','calibrate_observables','choose_observable_chart']

from .hierarchical_observables import HierarchicalObservablePERC
from .hierarchical_training import fit_hierarchical, acquire_observable_batch, active_learning_round
from .electronic_baseline import RHFBaseline, delta_record, physical_cartesian_response
from .cartesian_response import field_energy, fit_field_tensors
from .spin_tensor_reference import SpinMoments, fci_spin_state
__all__ += ["HierarchicalObservablePERC","fit_hierarchical","acquire_observable_batch","active_learning_round",
            "RHFBaseline","delta_record","physical_cartesian_response","field_energy","fit_field_tensors","SpinMoments","fci_spin_state"]

from .mps_solver import su2_dmrg
from .correlated import molecular_su2_dmrg
__all__ += ["su2_dmrg", "molecular_su2_dmrg"]

from .compression.reduced_engine import adaptive_reduced_dmrg, molecular_reduced_dmrg
__all__ += ["adaptive_reduced_dmrg", "molecular_reduced_dmrg"]

from .compression.compiled_wigner import adaptive_compiled_dmrg, molecular_compiled_dmrg, integral_direct_dmrg
__all__ += ["adaptive_compiled_dmrg", "molecular_compiled_dmrg", "integral_direct_dmrg"]

from .compression.native_wigner import NativeWigner, build_wigner, adaptive_native_dmrg, molecular_native_dmrg
from .compression.recursive_hamiltonian import native_integral_dmrg, joint_native_search
from .compression.active_space import project_active_space
from .compression.global_response import global_field_response
__all__ += ["NativeWigner", "build_wigner", "adaptive_native_dmrg", "molecular_native_dmrg", "native_integral_dmrg", "joint_native_search", "project_active_space", "global_field_response"]

from .compression.complementary import adaptive_complementary_dmrg
__all__ += ["adaptive_complementary_dmrg"]

from .compression.weighted_complementary import (WeightedSU2, build_weighted, weighted_tree,
    adaptive_weighted_dmrg, warm_rank, orbital_information, screened_weighted_search)
__all__ += ["WeightedSU2", "build_weighted", "weighted_tree", "adaptive_weighted_dmrg",
            "warm_rank", "orbital_information", "screened_weighted_search"]

from .compression.operator_schmidt import SchmidtSU2, ProjectedSU2, joint_schmidt_search, prune_state_sectors
from .compression.pair_schmidt import pair_collective
from .compression.selective_rank import selective_rank_plan, grow_selective
__all__ += ["SchmidtSU2", "ProjectedSU2", "joint_schmidt_search", "prune_state_sectors", "pair_collective", "selective_rank_plan", "grow_selective"]

# Optional independent QM/MM reference bridges (no external imports at import time).
from .qmmm import QMResult, ElectronicCCANNAdapter, Block2Adapter
__all__ += ["QMResult", "ElectronicCCANNAdapter", "Block2Adapter"]

# Native adaptive energetic topology planning primitives.
from .adaptive_topology import AdaptiveComplex, AdaptiveCellPotential, self_consistent_topology
__all__ += ['AdaptiveComplex', 'AdaptiveCellPotential', 'self_consistent_topology']

from .solver import FragmentChart, plan_native_fragments, topology_policy
from .compression.operator_schmidt import adaptive_schmidt_search, topology_adaptive_dmrg
from .qmmm import native_qmmm_resolution
__all__ += ["FragmentChart","plan_native_fragments","topology_policy","adaptive_schmidt_search","topology_adaptive_dmrg","native_qmmm_resolution"]

from .topology_refinement import Representation, select_representation, refine_with_bounds, device_connected_cells
from .compression.state_transport import transport_state
from .qmmm import adaptive_qmmm
__all__ += ["Representation","select_representation","refine_with_bounds","device_connected_cells","transport_state","adaptive_qmmm"]

from .topology_refinement import GroupedOmissionCalibration
__all__ += ['GroupedOmissionCalibration']

from .topology_learning import LogRidge, electronic_features, representation_features, learned_representation_search
from .device_contractions import incidence_apply, grouped_bilinear
from .compression.local_transport import local_transport
from .reactive_boundary import link_boundary_resolution
__all__ += ["LogRidge","electronic_features","representation_features","learned_representation_search","incidence_apply","grouped_bilinear","local_transport","link_boundary_resolution"]

from .complex import ChainComplex, CellMetric, HodgeOperator, chain_defect, embedded_chains
from .hierarchical_incidence import generalized_incidence, incidence_gram, CellularSheaf
from .topological_renormalization import chain_map_defect, chain_reduce
from .hierarchical_response import hodge_response
from .device_contractions import DeviceHodge
__all__ += ["ChainComplex","CellMetric","HodgeOperator","chain_defect","embedded_chains","generalized_incidence","incidence_gram","CellularSheaf","chain_map_defect","chain_reduce","hodge_response","DeviceHodge"]

from .complex import OperatorMetric, MatrixFreeHodge
from .energetic_persistence import embedded_persistence, sheaf_persistence
from .hierarchical_incidence import ConsistentRestrictionMaps
from .hierarchical_response import matrix_free_hodge_response
__all__ += ["OperatorMetric","MatrixFreeHodge","embedded_persistence","sheaf_persistence","ConsistentRestrictionMaps","matrix_free_hodge_response"]

from .topological_renormalization import sparse_chain_reduce
from .device_contractions import device_cancel_pivot
from .topology_learning import fit_joint_topology_policy
__all__ += ["sparse_chain_reduce","device_cancel_pivot","fit_joint_topology_policy"]

from .hierarchical_incidence import EnergeticSheafModel, energetic_sheaf_quadratic
from .topology_refinement import EnergeticSheafRepresentation
from .self_consistent_topology import EnergeticSheafResult, self_consistent_energetic_sheaf
__all__ += ["EnergeticSheafModel","energetic_sheaf_quadratic","EnergeticSheafRepresentation","EnergeticSheafResult","self_consistent_energetic_sheaf"]

from .topology_learning import fit_energetic_sheaf, energetic_sheaf_errors
__all__ += ["fit_energetic_sheaf","energetic_sheaf_errors"]

from .electronic import ElectronicSheafResult, coupled_active_space
__all__ += ["ElectronicSheafResult","coupled_active_space"]

from .electronic import SpinSectorEmbedding, NonlinearEmbeddingResult, nonlinear_embedding, nonlinear_sheaf_active_space
from .hierarchical_incidence import TransferableSheafCoupling
__all__ += ["SpinSectorEmbedding","NonlinearEmbeddingResult","nonlinear_embedding","nonlinear_sheaf_active_space","TransferableSheafCoupling"]

from .topology_learning import fit_nonlinear_embedding
__all__ += ["fit_nonlinear_embedding"]

from .electronic import learned_nonlinear_sheaf
__all__ += ["learned_nonlinear_sheaf"]

from .compression.variational_response import TensorEmbeddingResult, nonlinear_tensor_embedding
from .electronic import nonlinear_tensor_sheaf_active_space, learned_tensor_sheaf
__all__ += ["TensorEmbeddingResult","nonlinear_tensor_embedding","nonlinear_tensor_sheaf_active_space","learned_tensor_sheaf"]

from .gradients import coupled_molecular_forces
__all__ += ['coupled_molecular_forces']

# Hybrid hyperspherical geometry; native orbital Hamiltonian remains intact.
from .hyperspherical import jacobi_coordinates, jacobi_rotation, harmonic_labels, invariant_stalk, spectral_features, recouple
from .hyperspherical_embedding import SpectralResolution, solve_hybrid, force_environment
__all__ += ["jacobi_coordinates", "jacobi_rotation", "harmonic_labels", "invariant_stalk", "spectral_features", "recouple", "SpectralResolution", "solve_hybrid", "force_environment"]

from .hyperspherical_tensor import AngularTree, AngularMPO, analytic_recoupling, tt_round, tt_residual
from .hyperspherical_dynamics import lowest_states, hybrid_quadrature_ritz, stationary_chart_energy, CovariantRadial
__all__ += ["AngularTree","AngularMPO","analytic_recoupling","tt_round","tt_residual","lowest_states","hybrid_quadrature_ritz","stationary_chart_energy","CovariantRadial"]

from .atg_ccann import (ATGCCANN, ATGPhysicalCCANN, MessagePlan, exact_operator_basis,
    compiled_linear_messages, spectral_push_forward, native_tensor_parameters, solve_atg_tensor_embedding)
__all__ += ["ATGCCANN","ATGPhysicalCCANN","MessagePlan","exact_operator_basis",
    "compiled_linear_messages","spectral_push_forward","native_tensor_parameters","solve_atg_tensor_embedding"]

from .electron_nuclear_ccann import ModalChannel, FieldChannel, CCANNFeedback, VariationalENField, CoupledCCANNEN
__all__ += ["ModalChannel", "FieldChannel", "CCANNFeedback", "VariationalENField", "CoupledCCANNEN"]

from .gyrosimplex import (
    ChartFit, boost, coherent_density, fit_chart, gyro_sum, invariant_mass,
    lorentz_lift, pauli, project, refine_chart, spin_density,
)
from .gyro_fields import face_distance, gyro_field, kraus_transport, logical_bloch

__all__ += [
    "ChartFit", "boost", "coherent_density", "fit_chart", "gyro_sum", "invariant_mass",
    "lorentz_lift", "pauli", "project", "refine_chart", "spin_density", "face_distance", "gyro_field",
    "kraus_transport", "logical_bloch",
]

from .mlip import PERCMLIP, PERCEN, PERCCCANN
__all__ += ["PERCMLIP", "PERCEN", "PERCCCANN"]

from .stokes import (SpaceTimeComplex, CochainTransfer, SharedChannels,
                     ScreenedHodge, ConservativeTensorComputer, adaptive_transfer,
                     conservative_flux, compressed_response, strip_green)
__all__ += ["SpaceTimeComplex", "CochainTransfer", "SharedChannels", "ScreenedHodge",
            "ConservativeTensorComputer", "adaptive_transfer", "conservative_flux",
            "compressed_response", "strip_green"]

from .correlation_field import (
    ChargeMPO, ChargeMPS, ElectronicCertificate, CorrelationFieldResult,
    CorrelationMemory, solve_correlation_field, solve_adaptive_tensor_field,
    molecular_operator, round_charge_mpo, current_field, hubbard_trajectory,
    hubbard_step, one_rdm,
)
__all__ += ["ChargeMPO", "ChargeMPS", "ElectronicCertificate",
            "CorrelationFieldResult", "CorrelationMemory", "solve_correlation_field",
            "solve_adaptive_tensor_field", "molecular_operator", "round_charge_mpo",
            "current_field", "hubbard_trajectory", "hubbard_step", "one_rdm"]


from .block_response import ResponseResult, ResponseMemory, solve_block_response, density_sources, transfer_sources
__all__ += ["ResponseResult", "ResponseMemory", "solve_block_response", "density_sources", "transfer_sources"]

from .density_fitted_blocks import density_fitted_charge_mpo
__all__ += ["density_fitted_charge_mpo"]

from .dnc_transformer import GeneratorTransformer, GeneratorMemory, DNCTransformer, DNCResponse
__all__ += ["GeneratorTransformer", "GeneratorMemory", "DNCTransformer", "DNCResponse"]

from .physical_instruction import (PhysicalInstructionEngine, OperatorMemory, OrbitalTransport,
                                   RankAllocator, InstructionPolicy, FrozenCCANNWeights)
__all__ += ["PhysicalInstructionEngine", "OperatorMemory", "OrbitalTransport",
            "RankAllocator", "InstructionPolicy", "FrozenCCANNWeights"]

from .device_memory import DeviceMemory, DeviceGeneratorTransformer
__all__ += ["DeviceMemory", "DeviceGeneratorTransformer"]

from .density_field import (DensityField, SpatialHierarchy, OperatorDNC, JointTemporalModes,
                            purified_density, variational_energy, conservative_force)
__all__ += ["DensityField", "SpatialHierarchy", "OperatorDNC", "JointTemporalModes",
            "purified_density", "variational_energy", "conservative_force"]

from .density_control import LearnedRefinement
from .density_transport import OrbitalLink, transport_orbitals, orthonormal_frame, moving_frame_force
from .density_su2 import spin_tree_train, native_operator_expectation, sample_su2
__all__ += ["LearnedRefinement","OrbitalLink","transport_orbitals","orthonormal_frame",
            "moving_frame_force","spin_tree_train","native_operator_expectation","sample_su2"]

from .orbital_ordering import permute_orbitals, correlation_order
from .reduced_spin import reduced_expectation, reduced_contraction, reduced_sweep
from .coupled_response import optimize_coupled, coupled_response, molecular_energy_builder
__all__ += ["permute_orbitals","correlation_order","reduced_expectation","reduced_contraction","reduced_sweep",
            "optimize_coupled","coupled_response","molecular_energy_builder"]

from .density_control import BoundAwareRefinement
__all__ += ["BoundAwareRefinement"]

# Experimental shared arithmetic-geometry layer; all existing engines remain available.
from .arithmetic import (GeneratorModule, ArithmeticHamiltonian, ArithmeticGyrocell,
                         AtomicSector, AtomicChart, AtomicAtlas, ArithmeticHodge,
                         RationalAnchor, compile_fermion_hamiltonian, compile_connected_interactions)
__all__ += ["GeneratorModule","ArithmeticHamiltonian","ArithmeticGyrocell","AtomicSector",
            "AtomicChart","AtomicAtlas","ArithmeticHodge","RationalAnchor",
            "compile_fermion_hamiltonian", "compile_connected_interactions"]
