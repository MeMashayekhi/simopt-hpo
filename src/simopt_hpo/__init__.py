"""simopt-hpo: simulation-optimization hyperparameter search for noisy objectives.

Implements SimOpt-HPO, a search-then-race procedure: Optuna's TPE (with occasional
uniform draws) proposes configurations for most of the budget, and the rest of the
budget races the best few configurations on fresh data splits, so the returned
configuration and its reported score rest on pooled replications rather than on a
single lucky evaluation. Also provides baselines and a nested-CV benchmark harness.
"""

from importlib.metadata import version as _version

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
    run_optuna_tpe,
    run_random_search,
    run_simopt_hpo,
    score_predictions,
    summarize_results,
    svc_builder,
)

__version__ = _version("simopt-hpo")  # single source: pyproject.toml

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
    "run_optuna_tpe",
    "run_random_search",
    "run_simopt_hpo",
    "score_predictions",
    "search_space_for",
    "summarize_results",
    "svc_builder",
]
