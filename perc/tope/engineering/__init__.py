"""
ToPE Protein Engineering Engine
================================

Forward (scoring) and inverse (proposing) mutation design on top of the
ToPE active-site representation.

Quick start
-----------
    from perc.tope.data.active_site import ActiveSite
    from perc.tope.engineering import (
        EngineeringEngine, EngineConfig, Mutation, AttributionScorer,
        SaturationScan, BeamSearch, MCMCSearch,
    )

    # Score a specific mutation set (forward)
    engine = EngineeringEngine(
        scorer=AttributionScorer(),
        search=SaturationScan(top_k=20),
    )
    score = engine.score(active_site, [Mutation(chain="A", resnum=57, target_aa="ALA")])

    # Propose mutations (inverse)
    candidates = engine.propose(active_site, objective="maximize")

The engine is deliberately decoupled from any specific neural scoring
backend: the `ToPEModelScorer` takes a user-supplied callable mapping
`ActiveSite -> float`, so it can wrap whatever featurisation pipeline the
caller has already wired up to `ToPEModel.forward`.
"""

from perc.tope.engineering.config import EngineConfig
from perc.tope.engineering.mutation import (
    Mutation,
    MutationSet,
    Repacker,
    apply_mutations,
)
from perc.tope.engineering.scoring import (
    ScorerProtocol,
    ScoredMutationSet,
    AttributionScorer,
    ToPEModelScorer,
    DynamicsScorer,
)
from perc.tope.engineering.search import (
    SearchStrategy,
    SaturationScan,
    BeamSearch,
    MCMCSearch,
)
from perc.tope.engineering.engine import EngineeringEngine
from perc.tope.engineering.thermal import (
    ThermalCompositeScorer,
    BoltzmannFoldedFraction,
    ConstantEa,
    ConstantCooperativity,
    FoldedFractionScorer,
    ArrheniusEaScorer,
    CooperativityScorer,
    R_KCAL,
)

__all__ = [
    "EngineConfig",
    "Mutation",
    "MutationSet",
    "Repacker",
    "apply_mutations",
    "ScorerProtocol",
    "ScoredMutationSet",
    "AttributionScorer",
    "ToPEModelScorer",
    "DynamicsScorer",
    "SearchStrategy",
    "SaturationScan",
    "BeamSearch",
    "MCMCSearch",
    "EngineeringEngine",
    # Thermal composite
    "ThermalCompositeScorer",
    "BoltzmannFoldedFraction",
    "ConstantEa",
    "ConstantCooperativity",
    "FoldedFractionScorer",
    "ArrheniusEaScorer",
    "CooperativityScorer",
    "R_KCAL",
]
