"""
ToPE Training
=============
Training utilities, loss functions, and evaluation metrics.

Includes:
    - Multi-task loss with uncertainty weighting
    - Curriculum learning trainer
    - Comprehensive evaluation metrics and validation
"""

from perc.tope.training.trainer import ToPETrainer, TrainerConfig
from perc.tope.training.losses import (
    ECHierarchyConsistencyLoss,
    MultiTaskLoss,
    EnhancedMultiTaskLoss,
)
from perc.tope.training.labels import (
    ECVocabulary,
    encode_targets,
    active_tasks_for,
)
from perc.tope.training.bidirectional_losses import (
    BidirectionalLossConfig,
    BidirectionalPhysicsLoss,
    masked_gaussian_nll,
    symmetric_gaussian_kl,
)
from perc.tope.training.evaluation import (
    MetricAccumulator,
    FiltrationAttribution,
    IoffeInverseRecognition,
    LongRangeMutationValidator,
    AllostericPathwayVisualiser,
)
from perc.tope.training.domain_evaluation import boundary_f1, evaluate_domains

__all__ = [
    # Trainer
    "ToPETrainer",
    "TrainerConfig",
    # Losses
    "ECHierarchyConsistencyLoss",
    "MultiTaskLoss",
    "EnhancedMultiTaskLoss",
    # Label encoding (curated labels → training targets)
    "ECVocabulary",
    "encode_targets",
    "active_tasks_for",
    "BidirectionalLossConfig",
    "BidirectionalPhysicsLoss",
    "masked_gaussian_nll",
    "symmetric_gaussian_kl",
    # Evaluation
    "MetricAccumulator",
    "FiltrationAttribution",
    "IoffeInverseRecognition",
    "LongRangeMutationValidator",
    "AllostericPathwayVisualiser",
    "boundary_f1",
    "evaluate_domains",
]
