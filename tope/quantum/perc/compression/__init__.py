"""Compressed PERC physical operators."""
from .cholesky import ERIFactors,pivoted_cholesky,coulomb,coulomb_exchange
from .thc import THCFactors,fit_thc,select_thc_points
from .mpo import MPO, nbody_mpo, factorized_molecular_mpo
from .cumulants import rdm_element, observable, cumulant2, sparse_cumulant2
from .tensor_train import TensorTrain, tt_from_products, tt_from_sparse
from .hasse import HasseNetwork, Factor, contract_network
from .predictive import ReuseDecision, orbital_residual, predict_density, mps_residual, predict_tensor, encode_residual
from .adaptive import Candidate, allocate
from .multiscale import MassHierarchy, schur_action
from .predictive import cross_ao_overlap, transported_density_guess, warm_start_rhf

from .cholesky import differentiate_cholesky,rhf_factor_energy_derivative

from .smooth_resolution import (smooth_gate,Transition,Resolution,ladder_weights,weights_and_gradients,
    torch_energy_forces,Audit,AdaptiveResult,SmoothResolution,ccann_resolution,
    lifted_spatial_resolution,harmonic_free_energy_correction,verlet_step,switching_work,canonical_step)
from .adaptive_operators import BlendedERI,blend_mpo,blend_tt,align_factor_block,align_tensor_bonds
# Native adapter imports molecular_integrals and electronic.rhf lazily to avoid
# circular imports during initial package loading.
def __getattr__(name):
    if name=="AdaptiveCholeskyRHF":
        from .adaptive_rhf import AdaptiveCholeskyRHF
        return AdaptiveCholeskyRHF
    raise AttributeError(name)

from .adaptive_operators import OperatorResolution,SmoothOperatorFamily,align_thc_permutation

from .spectral import smooth_spectral_filter
from .manybody_reference import ManyBodyReference,fragment_expansion,native_rhf_subset
from .learned_resolution import (ResolutionCCANN,ResolutionRecord,normalized_errors,score_loss,
    empirical_margin,learned_transitions,adaptive_prediction,adaptive_loss,evaluate_records)

from .joint_resolution import (JointRecord,JointResolutionCCANN,supervised_loss,joint_loss,
    calibrate_ensemble,ensemble_prediction,candidate_weights,joint_prediction,evaluate_joint,
    local_jet_prediction,local_potential)
from .reference_extensions import (CorrelatedReference,native_correlated,correlated_subset,
    native_fragment_energy,precision_audit,compressed_rank_reference)

from .joint_resolution import JointPolicy

from .geometric import GeometricCompression, compress_geometric, mean_width

from .observable_resources import (Observable, ResourceCandidate, ResourcePlan, product_observable,
    optimize_observable_resources, optimize_independent_observables)

from .variational_resources import (Target, ChargeLayout, Chart, Fit, path_layout, target_values,
    fit_cores, search_resources, order_charts, contract_fit, ResourcePredictor, conservative_energy)

# Spin/tree reference compression (SymPy and NetworkX required).
from .spin_tree import Site, SpinTree, spin_site, orbital_site, SectorOperator, trees as spin_tree_candidates, search as search_spin_trees
from .graph_resources import GraphState, candidate_graphs, optimize_graphs
from .resource_extensions import (generate_cells, ccann_order_charts, CorrelatedCellHead, field_response,
    exact_cartesian_response, response_subspaces, audit_response, smooth_energy, trajectory, NeighborRanker)

from .su2_dmrg import SU2TreeDMRG, DMRGResult, adaptive_su2_dmrg, molecular_su2_dmrg

from .reduced_engine import (MatrixFreeSU2, ReorderedSU2, adaptive_reduced_dmrg,
    molecular_reduced_dmrg, reduced_expectation, observable_truncate, rotate_right,
    recouple6, recouple9, reorder_mpo)
from .native_blocks import NativeGram, build_native

from .compiled_wigner import (CompiledSU2, adaptive_compiled_dmrg, molecular_compiled_dmrg,
    integral_direct_dmrg, canonical_center, local_response, response_target_bond)
from .direct_integrals import IntegralColumns, DensityFactors, FactorHamiltonian, pivoted_columns

from .native_wigner import (NativeWigner, NativeSU2, build_wigner, adaptive_native_dmrg, molecular_native_dmrg)
from .recursive_hamiltonian import (RecursiveHamiltonian, native_integral_dmrg, joint_native_search)
from .active_space import project_active_space
from .global_response import TreeResponse, global_field_response, cross_overlap

from .complementary import (GroupedWigner, build_complementary, complementary_cut,
    ComplementarySU2, adaptive_complementary_dmrg)
from .seniority_zero import solve_pairs

from .weighted_complementary import (WeightedTree, WeightedSU2, build_weighted,
    weighted_tree, canonicalize_leaf_channels, adaptive_weighted_dmrg, warm_rank,
    orbital_information, screen_integrals, screened_weighted_search)

from .operator_schmidt import (CollectiveTree, SchmidtSU2, ProjectedSU2,
    gram_environments, schmidt_cut, graded_schmidt, compress_tree, collective_tree,
    prune_state_sectors, joint_schmidt_search)
from .pair_schmidt import pair_collective, pair_transfer_matrix
from .selective_rank import selective_rank_plan, grow_selective
