"""PERC core adaptive energetic topology API (no protein-specific dependencies)."""
from .adaptive_complex import AdaptiveComplex
from .physical_filtration import physical_scores,superlevel
from .cell_discovery import connected_candidates
from .energetic_persistence import persistence
from .observable_complex import observable_complexes,union_complex
from .hierarchical_partition import correlation_hierarchy
from .adaptive_tensor_topology import schmidt_rank,choose_tensor_topology
from .topological_renormalization import schur_reduce
from .topology_transport import smooth_gate,blend_energy,align_frame
from .complex_error_estimator import ErrorAudit,audit_omission
from .self_consistent_topology import TopologyResult,self_consistent_topology
from .adaptive_complex_dynamics import AdaptiveCellPotential,energy_force,verlet

__all__=["AdaptiveComplex","physical_scores","superlevel","connected_candidates","persistence",
         "observable_complexes","union_complex","correlation_hierarchy","schmidt_rank",
         "choose_tensor_topology","schur_reduce","smooth_gate","blend_energy","align_frame",
         "ErrorAudit","audit_omission","TopologyResult","self_consistent_topology",
         "AdaptiveCellPotential","energy_force","verlet"]

from .solver import (FragmentChart, device_pairs, plan_native_fragments,
                          solver_resolution, fragment_resolution, topology_policy)
from .compression.operator_schmidt import adaptive_schmidt_search, topology_adaptive_dmrg, spin_tree_from_complex
from .qmmm import native_qmmm_resolution, topology_verlet_step
from .hierarchical_response import topology_response
__all__ += ["FragmentChart","device_pairs","plan_native_fragments","solver_resolution","fragment_resolution",
            "topology_policy","adaptive_schmidt_search","topology_adaptive_dmrg","spin_tree_from_complex",
            "native_qmmm_resolution","topology_verlet_step","topology_response"]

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
