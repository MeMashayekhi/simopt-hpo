# simopt-hpo

Simulation-optimization hyperparameter search for **noisy** objectives.

The validation score of a model depends on the random data split and on stochastic
training, so hyperparameter optimization (HPO) is a noisy problem: the configuration with
the best single score is often a lucky one, and its score is optimistic. `simopt-hpo`
treats HPO as a simulation-optimization problem and implements **SimOpt-HPO**, a
search-then-race procedure:

1. **Search** (80% of the budget by default). Optuna's TPE proposes new configurations;
   with a small probability a configuration is drawn uniformly instead, so every
   configuration keeps positive probability.
2. **Race** (the rest). The three configurations with the highest pooled mean are
   re-evaluated on fresh, independent data splits, the least-replicated first.

It returns the configuration with the highest pooled mean and reports that mean, which is
far less optimistic than a best-of-many single score. On finite search spaces the returned
configuration is consistent as the budget grows.

The package also contains a nested cross-validation / repeated-holdout benchmark harness
and baselines (random search, Optuna TPE, SMAC3, BOHB, DEHB).

## Install

```bash
pip install simopt-hpo                 # core: numpy, pandas, scikit-learn, optuna
pip install "simopt-hpo[baselines]"    # + SMAC3 and ConfigSpace for SMAC3/BOHB baselines
```

With uv: `uv add simopt-hpo`.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from simopt_hpo import SVC_SPACE, run_simopt_hpo, svc_builder

X, y = load_breast_cancer(return_X_y=True)
result = run_simopt_hpo(svc_builder, SVC_SPACE, X, y, n_iter=40, seed=0)
print(result.best_config, result.best_score)
print(result.history.tail())   # action: T (TPE), G (uniform draw), R (race replication)
```

Options: `race_frac` (share of the budget spent racing, default 0.2), `n_contenders`
(finalists, default 3), `uniform_global_prob` (uniform-draw probability in the search
phase, default 0.1), `inner_splits` and `inner_repeats` (the cross-validation used for each
evaluation), and `metric`.

Define your own search space with `SearchSpace`, `FloatParam`, `IntParam` and
`CategoricalParam`, and pass any `builder(config, seed) -> sklearn-style estimator`.

## Earlier versions

Version 0.1.0 also contained the development-stage variants (an adaptive four-action
controller and its TPE/common-random-numbers variants), and named SimOpt-HPO `ashet_race`.
They were removed in 0.2.0; check out the `v0.1.0` tag of the repository to use them. SimOpt-HPO itself gives identical results in both versions for the same seed.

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
