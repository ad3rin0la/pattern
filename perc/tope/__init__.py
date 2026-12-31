"""
ToPE: Topological Pattern Recognition for Enzymes
==================================================

A computational biology framework for predicting enzyme function from
structure using persistent sheaf Laplacians and topological deep learning.

Subpackages:
    perc.tope.data        - Data curation pipeline (M-CSA, PDB, BRENDA, TopEC)
    perc.tope.topology    - Topological encoding (TTN, phonon topology, transfer pathways)
    perc.tope.models      - Neural network architectures (TCPNet, multi-subunit, p-Laplacian)
    perc.tope.training    - Training utilities, losses, and evaluation metrics
    perc.tope.attribution - Multi-scale attribution and OOD validation
    perc.tope.utils       - MCP adapters and shared utilities
    perc.quantum          - Differentiable electronic-structure primitives (Phase 5A)

Quick start::

    import perc.tope

    # Load and train a model
    from perc.tope.models import ToPEModel, ToPEConfig
    from perc.tope.training import ToPETrainer

    model = ToPEModel(ToPEConfig())
    trainer = ToPETrainer(model, train_loader, val_loader)
    trainer.fit(n_epochs=100)
"""

from perc.__version__ import __version__

# Core models (most common imports)
from perc.tope.models import (
    ToPEModel,
    ToPEConfig,
    CompleteToPEModel,
    CompleteToPEConfig,
    EnzymeTCPNet,
    TCPNetLayer,
    MultiSubunitToPEModel,
    CompletePToPEModel,
    MemoryOptimizedToPE,
)

# Training
from perc.tope.training import (
    ToPETrainer,
    MultiTaskLoss,
    EnhancedMultiTaskLoss,
)

# Attribution
from perc.tope.attribution import (
    MultiScaleAttributionAnalyzer,
    AttributionVisualizer,
)

# Data pipeline
from perc.tope.data import (
    CurationPipeline,
    CurationConfig,
    MCSAClient,
    PDBClient,
)

# Topology
from perc.tope.topology import (
    MultiParameterTTN,
    TriParameterTTN,
    HodgeLaplacianENM,
    TransferPathwayHead,
)

# Quantum (differentiable VOIP field — Phase 5A)
from perc.quantum import (
    AttentiveVOIPEncoder,
    VOIPSheafSectionBuilder,
    VOIPSIRENConfig,
)

# Protein engineering engine
from perc.tope.engineering import (
    EngineeringEngine,
    EngineConfig,
    Mutation,
    AttributionScorer,
    ToPEModelScorer,
    SaturationScan,
    BeamSearch,
    MCMCSearch,
)

# Dynamics scaffolding (NMA + free-energy stubs)
from perc.tope.dynamics import (
    NormalModeAnalysis,
    NMAConfig,
    predict_delta_g_unfold,
    predict_delta_g_dagger,
)

__all__ = [
    "__version__",
    # Models
    "ToPEModel",
    "ToPEConfig",
    "CompleteToPEModel",
    "CompleteToPEConfig",
    "EnzymeTCPNet",
    "TCPNetLayer",
    "MultiSubunitToPEModel",
    "CompletePToPEModel",
    "MemoryOptimizedToPE",
    # Training
    "ToPETrainer",
    "MultiTaskLoss",
    "EnhancedMultiTaskLoss",
    # Attribution
    "MultiScaleAttributionAnalyzer",
    "AttributionVisualizer",
    # Data
    "CurationPipeline",
    "CurationConfig",
    "MCSAClient",
    "PDBClient",
    # Topology
    "MultiParameterTTN",
    "TriParameterTTN",
    "HodgeLaplacianENM",
    "TransferPathwayHead",
    # Quantum
    "AttentiveVOIPEncoder",
    "VOIPSheafSectionBuilder",
    "VOIPSIRENConfig",
    # Engineering
    "EngineeringEngine",
    "EngineConfig",
    "Mutation",
    "AttributionScorer",
    "ToPEModelScorer",
    "SaturationScan",
    "BeamSearch",
    "MCMCSearch",
    # Dynamics
    "NormalModeAnalysis",
    "NMAConfig",
    "predict_delta_g_unfold",
    "predict_delta_g_dagger",
]
