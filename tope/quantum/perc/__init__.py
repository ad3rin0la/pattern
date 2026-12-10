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
