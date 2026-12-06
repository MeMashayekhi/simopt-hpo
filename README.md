# simopt-hpo

Simulation-optimization hyperparameter search for **noisy** objectives.

Validation loss of a model depends on random data splits and stochastic training, so
hyperparameter optimization (HPO) is a noisy problem. `simopt-hpo` treats it as a
simulation-optimization problem and implements **adaptive ASHET** (Adaptive
Simulation-optimization Hyperparameter Exploration-exploitation Tradeoff). The search
adaptively reallocates effort among four actions (global, local, incumbent refinement and
choice-set search) using online performance feedback, while every action keeps a
probability floor so that the convergence conditions of the simulation-optimization
formulation continue to hold.

The package also contains a nested cross-validation / repeated-holdout benchmark harness
and baselines (Random Search, Optuna/TPE, SMAC3, BOHB, DEHB).

## Install

```bash
pip install simopt-hpo                 # core: numpy, pandas, scikit-learn
pip install "simopt-hpo[baselines]"    # + Optuna, SMAC3 for baseline comparisons
```

With uv: `uv add simopt-hpo`.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from simopt_hpo import SVC_SPACE, run_adaptive_ashet, svc_builder

X, y = load_breast_cancer(return_X_y=True)
result = run_adaptive_ashet(svc_builder, SVC_SPACE, X, y, n_iter=40, seed=0)
print(result.best_config, result.best_score)
print(result.history.tail())   # per-iteration actions and action probabilities
```

Define your own search space with `SearchSpace`, `FloatParam`, `IntParam` and
`CategoricalParam`, and pass any `builder(config, seed) -> sklearn-style estimator`.

`floor_schedule='log'` uses the decaying floor `eps_t = min(0.2, floor_scale / log(t + 2))`
with the simplex projection `p_t(a) = eps_t + (1 - 4 eps_t) p~_t(a)`; the default
`'constant'` keeps `p_t(a) >= min_prob`.

## Reproducing the paper experiments

See [benchmarks/README.md](https://github.com/MeMashayekhi/simopt-hpo/blob/main/benchmarks/README.md). Benchmark datasets are fetched from
OpenML at run time and are not distributed with this package.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests
```

## Citing

See [CITATION.cff](https://github.com/MeMashayekhi/simopt-hpo/blob/main/CITATION.cff). Please cite the software
([doi:10.5281/zenodo.24908333](https://doi.org/10.5281/zenodo.24908333)) and the
accompanying paper.

## License

MIT. See [LICENSE](https://github.com/MeMashayekhi/simopt-hpo/blob/main/LICENSE).
