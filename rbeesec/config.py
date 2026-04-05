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
