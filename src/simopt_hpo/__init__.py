"""simopt-hpo: simulation-optimization hyperparameter search for noisy objectives.

Implements adaptive ASHET (Adaptive Simulation-optimization Hyperparameter
Exploration-exploitation Tradeoff), which adaptively reallocates search effort among
global, local, refinement and choice-set actions while keeping every action's
probability above a floor, plus a nested-CV benchmark harness.
"""

from .config import (
    GBM_SPACE,
    MLP_SPACE,
    SVC_SPACE,
    SVR_SPACE,
    TASK_METRIC,
    CategoricalParam,
    FloatParam,
    IntParam,
    SearchSpace,
    search_space_for,
)
from .optimizers import (
    SearchResult,
    make_builder,
    mlp_builder,
    nested_cv_benchmark,
    repeated_holdout_benchmark,
    run_adaptive_ashet,
    run_ashet_v2,
    run_random_search,
    score_predictions,
    summarize_results,
    svc_builder,
)

__version__ = "0.1.0"

__all__ = [
    "CategoricalParam",
    "FloatParam",
    "GBM_SPACE",
    "IntParam",
    "MLP_SPACE",
    "SVC_SPACE",
    "SVR_SPACE",
    "TASK_METRIC",
    "SearchResult",
    "SearchSpace",
    "__version__",
    "make_builder",
    "mlp_builder",
    "nested_cv_benchmark",
    "repeated_holdout_benchmark",
    "run_adaptive_ashet",
    "run_ashet_v2",
    "run_random_search",
    "score_predictions",
    "search_space_for",
    "summarize_results",
    "svc_builder",
]
