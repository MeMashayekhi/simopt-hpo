"""simopt-hpo: simulation-optimization hyperparameter search for noisy objectives.

Implements adaptive ASHET (Adaptive Simulation-optimization Hyperparameter
Exploration-exploitation Tradeoff), which adaptively reallocates search effort among
global, local, refinement and choice-set actions while keeping every action's
probability above a floor, plus a nested-CV benchmark harness.
"""

from .config import (
    MLP_SPACE,
    SVC_SPACE,
    CategoricalParam,
    FloatParam,
    IntParam,
    SearchSpace,
)
from .optimizers import (
    SearchResult,
    mlp_builder,
    nested_cv_benchmark,
    repeated_holdout_benchmark,
    run_adaptive_ashet,
    run_ashet_v2,
    run_random_search,
    summarize_results,
    svc_builder,
)

__version__ = "0.1.0"

__all__ = [
    "CategoricalParam",
    "FloatParam",
    "IntParam",
    "MLP_SPACE",
    "SVC_SPACE",
    "SearchResult",
    "SearchSpace",
    "__version__",
    "mlp_builder",
    "nested_cv_benchmark",
    "repeated_holdout_benchmark",
    "run_adaptive_ashet",
    "run_ashet_v2",
    "run_random_search",
    "summarize_results",
    "svc_builder",
]
