from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


@dataclass
class FloatParam:
    """Continuous hyperparameter sampled uniformly (or log-uniformly) in [low, high]."""
    low: float
    high: float
    log: bool = False


@dataclass
class IntParam:
    """Integer hyperparameter sampled uniformly in [low, high] (inclusive)."""
    low: int
    high: int


@dataclass
class CategoricalParam:
    """Discrete hyperparameter drawn from a fixed list of choices."""
    choices: list


ParamSpec = Union[FloatParam, IntParam, CategoricalParam]


@dataclass
class SearchSpace:
    """Ordered mapping from parameter name to its search-space specification."""
    params: dict[str, ParamSpec] = field(default_factory=dict)

    def __getitem__(self, key: str) -> ParamSpec:
        return self.params[key]

    def __iter__(self):
        return iter(self.params)

    def __len__(self) -> int:
        return len(self.params)

    def __contains__(self, key: object) -> bool:
        return key in self.params

    def items(self):
        return self.params.items()

    def keys(self):
        return self.params.keys()

    def values(self):
        return self.params.values()


# ---------------------------------------------------------------------------
# Pre-configured search spaces
# ---------------------------------------------------------------------------

SVC_SPACE = SearchSpace(params={
    'C':      FloatParam(low=1e-3, high=1e2,  log=True),
    'gamma':  FloatParam(low=1e-4, high=1e0,  log=True),
    'kernel': CategoricalParam(choices=['rbf', 'poly', 'sigmoid']),
})

MLP_SPACE = SearchSpace(params={
    'n_layers':           IntParam(low=1,    high=3),
    'hidden_units':       IntParam(low=32,   high=128),
    'learning_rate_init': FloatParam(low=1e-4, high=1e-1, log=True),
    'batch_size':         IntParam(low=16,   high=128),
    'alpha':              FloatParam(low=1e-6, high=1e-2, log=True),
    'activation':         CategoricalParam(choices=['relu', 'tanh']),
})

# Support vector regression: SVC_SPACE plus the width of the epsilon-insensitive tube
# (on the standardized target scale).
SVR_SPACE = SearchSpace(params={
    **SVC_SPACE.params,
    'epsilon': FloatParam(low=1e-3, high=1e0, log=True),
})

# Histogram gradient boosting (classifier and regressor share the space).
GBM_SPACE = SearchSpace(params={
    'learning_rate':     FloatParam(low=1e-2, high=3e-1, log=True),
    'max_iter':          IntParam(low=50,  high=500),
    'max_leaf_nodes':    IntParam(low=8,   high=128),
    'min_samples_leaf':  IntParam(low=5,   high=100),
    'l2_regularization': FloatParam(low=1e-6, high=1e1, log=True),
    'max_features':      FloatParam(low=0.3, high=1.0),
})

TASKS = ('classification', 'regression', 'multitarget_regression', 'multilabel_classification')
MODELS = ('svm', 'mlp', 'gbm')
TASK_METRIC = {
    'classification': 'balanced_accuracy',
    'regression': 'r2',
    'multitarget_regression': 'r2',
    'multilabel_classification': 'multilabel_balanced_accuracy',
}


def search_space_for(model: str, task: str) -> SearchSpace:
    """Search space of a model family for a task type."""
    if model == 'svm':
        return SVR_SPACE if task.endswith('regression') else SVC_SPACE
    if model == 'mlp':
        return MLP_SPACE
    if model == 'gbm':
        return GBM_SPACE
    raise ValueError(f'Unknown model: {model!r}; expected one of {MODELS}')
