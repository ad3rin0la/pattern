"""
ToPE Data Pipeline
==================
Curate enzyme active-site datasets from M-CSA + PDB + BRENDA/SABIO-RK
for topological pattern recognition in enzyme catalysis.

Supports multiple data sources:
    - M-CSA: Mechanism and Catalytic Site Atlas
    - PDB: Protein Data Bank structures
    - BRENDA/SABIO-RK: Kinetic parameters
    - TopEC: Pre-curated enzyme classification dataset

Usage:
    from perc.tope.data import CurationPipeline, CurationConfig

    config = CurationConfig(output_dir="./data")
    pipeline = CurationPipeline(config)
    dataset = pipeline.run()
"""

from perc.tope.data.pipeline import CurationPipeline
from perc.tope.data.config import CurationConfig, PipelineConfig
from perc.tope.data.kinetics_client import KineticsAggregator
from perc.tope.data.active_site import (
    ResidueRecord,
    ActiveSite,
    ActiveSiteExtractor,
)
from perc.tope.data.mcsa_client import MCSAClient, MCSAEntry, CatalyticResidue
from perc.tope.data.pdb_client import PDBClient
from perc.tope.data.features import FeatureComputer, ActiveSiteFeatures
from perc.tope.data.dataset import DatasetBuilder, DatasetRecord
from perc.tope.data.bfactor import (
    BFactorRecord,
    BFactorDataset,
    BFactorFilter,
    extract_bfactors_from_structure,
    ingest_directory,
    stratified_split,
    build_dataset,
)
from perc.tope.data.topec_ingestion import (
    IngestionConfig,
    ToPERecord,
    KineticsRecord,
    ZoneStats,
    run_ingestion,
    discover_topec_csvs,
    parse_topec_csv,
    build_ec_class_mapping,
    enrich_with_kinetics,
    locate_pdb_files,
    compute_zone_stats_from_pdb,
    assign_splits,
    assemble_index,
    export_index,
)

__all__ = [
    # Core pipeline
    "CurationPipeline",
    "CurationConfig",
    "PipelineConfig",
    "KineticsAggregator",
    # Active site extraction
    "ResidueRecord",
    "ActiveSite",
    "ActiveSiteExtractor",
    # Data sources
    "MCSAClient",
    "MCSAEntry",
    "CatalyticResidue",
    "PDBClient",
    # Features
    "FeatureComputer",
    "ActiveSiteFeatures",
    # Dataset
    "DatasetBuilder",
    "DatasetRecord",
    # B-factor calibration data
    "BFactorRecord",
    "BFactorDataset",
    "BFactorFilter",
    "extract_bfactors_from_structure",
    "ingest_directory",
    "stratified_split",
    "build_dataset",
    # TopEC ingestion
    "IngestionConfig",
    "ToPERecord",
    "KineticsRecord",
    "ZoneStats",
    "run_ingestion",
    "discover_topec_csvs",
    "parse_topec_csv",
    "build_ec_class_mapping",
    "enrich_with_kinetics",
    "locate_pdb_files",
    "compute_zone_stats_from_pdb",
    "assign_splits",
    "assemble_index",
    "export_index",
]
