"""Test that all ToPE modules can be imported."""

import pytest


def test_import_tope_package():
    """Test importing top-level tope package."""
    import tope

    assert hasattr(tope, '__version__')
    assert hasattr(tope, 'ToPEModel')
    assert hasattr(tope, 'ToPEConfig')
    assert hasattr(tope, 'ToPETrainer')


def test_import_models():
    """Test importing model components."""
    from perc.tope.models import (
        ToPEModel,
        ToPEConfig,
        CompleteToPEModel,
        CompleteToPEConfig,
        EnzymeTCPNet,
        TCPNetLayer,
    )


def test_import_memory_optimized():
    """Test importing memory-optimized components."""
    from perc.tope.models import (
        MemoryOptimizedToPE,
        MemoryOptimizedConfig,
        MemoryOptimizedTrainer,
        TTNConfig,
        TTNPersistentEncoder,
        CheckpointedTCPNet,
    )


def test_import_ttn():
    """Test importing TTN persistent homology."""
    from perc.tope.topology import (
        MultiParameterTTN,
        TTNPHConfig,
        MultiParameterFiltration,
        TTNNode,
    )


def test_import_multi_subunit():
    """Test importing multi-subunit components."""
    from perc.tope.models import (
        MultiSubunitToPEModel,
        MultiSubunitToPEConfig,
        MultiSubunitPCCBuilder,
        AllostericCooperativityHead,
    )


def test_import_p_laplacian():
    """Test importing p-Laplacian components."""
    from perc.tope.models import (
        CompletePToPEModel,
        LearnablePLaplacianToPE,
        MechanisticAnalyzer,
        NodalDomainExtractor,
    )


def test_import_attribution():
    """Test importing attribution components."""
    from perc.tope.attribution import (
        MultiScaleAttributionAnalyzer,
        StratifiedOODValidator,
        AttributionVisualizer,
    )


def test_import_mcp_adapters():
    """Test importing MCP adapters."""
    from perc.tope.utils import (
        MCPAdapter,
        AlphaFoldMCPAdapter,
        ChEMBLMCPAdapter,
        PubChemMCPAdapter,
        MCPEnhancedPipeline,
    )


def test_import_cc_attention():
    """Test importing CCANN attention primitives."""
    from perc.tope.models import (
        CCAttentionPushForward,
        CCAttentionBlock,
        AttentionMergeNode,
    )


def test_import_data():
    """Test importing data curation package."""
    from perc.tope.data import (
        CurationPipeline,
        CurationConfig,
        MCSAClient,
        PDBClient,
        ActiveSiteExtractor,
    )


def test_import_training():
    """Test importing training components."""
    from perc.tope.training import (
        ToPETrainer,
        MultiTaskLoss,
        EnhancedMultiTaskLoss,
        MetricAccumulator,
    )


def test_import_bidirectional_physics():
    from perc.tope.models import BidirectionalPhysicsConfig, BidirectionalPhysicsToPE
    from perc.tope.training import BidirectionalLossConfig, BidirectionalPhysicsLoss


def test_import_topology():
    """Test importing topology components."""
    from perc.tope.topology import (
        HodgeLaplacianENM,
        SheafENM,
        TransferPathwayHead,
        TriParameterTTN,
    )


def test_import_phonon():
    """Test importing phonon topology components."""
    from perc.tope.topology import (
        compute_localization_landscape,
        identify_thermal_hotspots,
        build_cofactor_3cells,
        PhononTopologyFeatures,
    )


def test_import_transfer_pathways():
    """Test importing transfer pathway components."""
    from perc.tope.topology import (
        PathwayType,
        TransferPathwayConfig,
        TransferPathwayHead,
        TransferPathwayLoss,
        TransferPathwayVisualizer,
        extract_transfer_pathway_graph,
    )


def test_import_quantum():
    """Test importing Phase 5A quantum VOIP-SIREN components."""
    from perc.quantum import (
        AttentiveVOIPEncoder,
        VOIPSheafSectionBuilder,
        VOIPSIRENConfig,
        XTBContextEncoder,
        BandAttention,
        SpatialGlobalAttention,
        VOIPSIRENField,
        SpectralPosEncoding,
        BandSIREN,
        SubstrateVOIPCrossAttention,
    )


def test_import_sheaf_voip_shim():
    """Test importing the sheaf-section conversion shim."""
    from perc.tope.topology import sheaf_sections_from_voip_tensor
