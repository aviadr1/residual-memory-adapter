"""Residual Memory Adapter (RMA).

A removable nonparametric adapter for frozen predictors. The base model is never
modified. RMA keeps a rolling memory of the base model's recent residuals,
combines global recalibration with local kernel corrections, keeps the frozen
base as one of the candidate experts, and supports instant rollback
(``disable()``) and selective removal of buffered rows (``evict(ids)``).

Main classes:
    UniversalAdapter        self-selecting 5-channel residual adapter (global, temporal, entity, similarity, pending)
    PendingOrderAdapter     adjust checkout ETAs using deliveries and open orders
    ForecastAdapter         prediction-only correction of ordered forecast blocks
    ResidualMemoryAdapter   streaming adapter for frozen GBDTs
    RepresentationAdapter   experimental adapter for frozen ``(phi(x), m0(x))`` predictors
    StaticResidualAdapter   offline post-processor for a fitted K-fold GBDT ensemble
    FrozenAdaptiveMixture   wrapper with a proved ln 2 log-loss budget (immediate labels)
    BinaryLossBudget        issue-time binary log-loss budget under arbitrary settlement order
    DelayedSafetyEnvelope   tempered Fixed-Share wrapper for delayed/batched streams (heuristic)
    SettledEvidenceMixer    evidence mixer over settled binary forecasts
"""

from .adaptive import UniversalAdapter
from .budget import BinaryLossBudget
from .delivery import PendingOrderAdapter
from .evidence import SettledEvidenceMixer
from .forecast import ForecastAdapter, ForecastBlend
from .core import (
    CachedLeafEmbedder,
    StaticResidualAdapter,
    binary_logloss,
    block_dm_pval,
    sigmoid,
)
from .mixture import BatchForecastTicket, DelayedSafetyEnvelope, FrozenAdaptiveMixture
from .multiscale import TKRClassifier
from .online import DEFAULT_EXPERTS, ResidualMemoryAdapter, exact_local_irls_step
from .universal import (
    UNIVERSAL_3SCALE_EXPERTS,
    UNIVERSAL_DEFAULT_EXPERTS,
    RepresentationAdapter,
    UniversalExpertSpec,
    auto_select_layer,
    diagnose_representation,
    exact_multiclass_irls_step,
)

# Names from before the rename (MNMK), kept so existing code keeps working.
OnlineMNMK = ResidualMemoryAdapter
MNMKernel = StaticResidualAdapter
TreeKernelNewton = StaticResidualAdapter

__all__ = [
    "UniversalAdapter",
    "PendingOrderAdapter",
    "ForecastAdapter",
    "ForecastBlend",
    "SettledEvidenceMixer",
    "ResidualMemoryAdapter",
    "RepresentationAdapter",
    "UniversalExpertSpec",
    "UNIVERSAL_DEFAULT_EXPERTS",
    "UNIVERSAL_3SCALE_EXPERTS",
    "auto_select_layer",
    "diagnose_representation",
    "StaticResidualAdapter",
    "FrozenAdaptiveMixture",
    "DelayedSafetyEnvelope",
    "BinaryLossBudget",
    "BatchForecastTicket",
    "TKRClassifier",
    "CachedLeafEmbedder",
    "DEFAULT_EXPERTS",
    "binary_logloss",
    "block_dm_pval",
    "exact_local_irls_step",
    "exact_multiclass_irls_step",
    "sigmoid",
    # previous names
    "OnlineMNMK",
    "MNMKernel",
    "TreeKernelNewton",
]
__version__ = "0.6.0-dev"
