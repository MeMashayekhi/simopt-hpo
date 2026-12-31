
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit

from .config import (  # noqa: F401  (MLP_SPACE/SVC_SPACE re-exported)
    MLP_SPACE,
    SVC_SPACE,
    CategoricalParam,
    FloatParam,
    IntParam,
    SearchSpace,
)

log = logging.getLogger(__name__)


def _to_builtin(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def _slugify(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_')


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def _resolve_checkpoint_paths(output_dir: Optional[Path], stage: str, label: str) -> tuple[Optional[Path], Optional[Path]]:
    if output_dir is None:
        return None, None
    root = output_dir / 'checkpoints' / stage
    root.mkdir(parents=True, exist_ok=True)
    safe_label = _slugify(label)
    return (
        root / f'{safe_label}__results_checkpoint.csv',
        root / f'{safe_label}__history_checkpoint.csv',
    )


def _load_checkpoint_frame(path: Optional[Path], required_columns: set[str]) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        log.warning(f'Could not read checkpoint file {path}: {exc}. Ignoring checkpoint and continuing.')
        return pd.DataFrame()

    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        log.warning(
            f'Checkpoint file {path} is missing columns {sorted(missing_columns)}. '
            'Ignoring checkpoint and continuing.'
        )
        return pd.DataFrame()
    return frame


def _persist_checkpoint_frames(
    all_rows: list[dict[str, Any]],
    histories: list[pd.DataFrame],
    results_path: Optional[Path],
    history_path: Optional[Path],
) -> None:
    if results_path is None or history_path is None:
        return
    results_frame = pd.DataFrame(all_rows)
    history_frame = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(_write_csv_atomic, results_frame, results_path),
            executor.submit(_write_csv_atomic, history_frame, history_path),
        ]
        for future in futures:
            future.result()


def config_to_key(config: Dict[str, Any]) -> str:
    return json.dumps({k: _to_builtin(v) for k, v in sorted(config.items())}, sort_keys=True)


def sample_from_spec(spec: 'FloatParam | IntParam | CategoricalParam', rng: np.random.Generator):
    """Draw one value from the base distribution of a parameter.

    Uniform on linear-scale floats and integers, log-uniform on log-scale floats,
    uniform over categories.
    """
    if isinstance(spec, FloatParam):
        if spec.log:
            return float(np.exp(rng.uniform(np.log(spec.low), np.log(spec.high))))
        return float(rng.uniform(spec.low, spec.high))
    if isinstance(spec, IntParam):
        return int(rng.integers(spec.low, spec.high + 1))
    if isinstance(spec, CategoricalParam):
        # Draw an index, not a value: rng.choice would convert the choices to an array,
        # which fails on tuples and turns mixed lists into strings. The discarded first
        # draw keeps the random stream of v0.1.0, which the published benchmark needs for
        # bit-for-bit reproduction.
        rng.integers(len(spec.choices))
        value = spec.choices[int(rng.integers(len(spec.choices)))]
        return value.item() if isinstance(value, np.generic) else value
    raise ValueError(f'Unknown spec type: {type(spec)}')


def sample_global(space: SearchSpace, rng: np.random.Generator) -> Dict[str, Any]:
    return {k: sample_from_spec(v, rng) for k, v in space.items()}


SINGLE_LABEL_METRICS = ('accuracy', 'balanced_accuracy')
METRICS = SINGLE_LABEL_METRICS + ('r2', 'multilabel_balanced_accuracy')


def score_predictions(metric: str, y_true, y_pred) -> float:
    """Score predictions with a metric in [0, 1] (higher is better).

    ``'r2'`` is R^2 clipped at 0, averaged over targets for multi-target regression
    (each target clipped first). ``'multilabel_balanced_accuracy'`` is balanced accuracy
    averaged over the labels of a binary indicator matrix.
    """
    if metric == 'balanced_accuracy':
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == 'accuracy':
        return float(accuracy_score(y_true, y_pred))
    if metric == 'r2':
        r2 = np.atleast_1d(r2_score(y_true, y_pred, multioutput='raw_values'))
        return float(np.mean(np.clip(r2, 0.0, 1.0)))
    if metric == 'multilabel_balanced_accuracy':
        yt, yp = np.asarray(y_true), np.asarray(y_pred)
        return float(np.mean([balanced_accuracy_score(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]))
    raise ValueError(f'Unknown metric: {metric!r}; expected one of {METRICS}')


def _is_stratifiable(metric: str, y) -> bool:
    return metric in SINGLE_LABEL_METRICS and np.ndim(y) == 1


def _kfold(metric: str, y, n_splits: int, random_state: int):
    cls = StratifiedKFold if _is_stratifiable(metric, y) else KFold
    return cls(n_splits=n_splits, shuffle=True, random_state=random_state)


def _test_scores(metric: str, y_true, y_pred) -> Dict[str, float]:
    out = {'test_score': score_predictions(metric, y_true, y_pred)}
    if metric in SINGLE_LABEL_METRICS:
        out['test_accuracy'] = float(accuracy_score(y_true, y_pred))
        out['test_balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
    return out


def crossval_score(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    config: Dict[str, Any],
    X,
    y,
    n_splits: int = 3,
    repeats: int = 1,
    base_seed: int = 0,
    metric: str = 'accuracy',
    cv_workers: int = 1,
) -> Tuple[float, float, List[float]]:
    def _score_single_fold(tr, va, fold_seed: int) -> float:
        est = estimator_builder(config, fold_seed)
        est.fit(X[tr], y[tr])
        pred = est.predict(X[va])
        return score_predictions(metric, y[va], pred)

    scores = []
    tasks = []
    for r in range(repeats):
        cv = _kfold(metric, y, n_splits, base_seed + r)
        for fold_idx, (tr, va) in enumerate(cv.split(X, y), start=1):
            fold_seed = base_seed + (r * 1000) + fold_idx
            tasks.append((tr, va, fold_seed))

    if cv_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(cv_workers, len(tasks))) as executor:
            futures = [executor.submit(_score_single_fold, tr, va, fold_seed) for tr, va, fold_seed in tasks]
            scores = [future.result() for future in futures]
    else:
        scores = [_score_single_fold(tr, va, fold_seed) for tr, va, fold_seed in tasks]

    return float(np.mean(scores)), float(np.std(scores)), scores


@dataclass
class SearchResult:
    best_config: Dict[str, Any]
    best_score: float
    history: pd.DataFrame


def run_random_search(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    cv_workers: int = 1,
) -> SearchResult:
    rng = np.random.default_rng(seed)
    rows = []
    best_score = -np.inf
    best_config = None
    for t in range(n_iter):
        cfg = sample_global(space, rng)
        mean_score, std_score, _ = crossval_score(
            estimator_builder,
            cfg,
            X,
            y,
            inner_splits,
            inner_repeats,
            seed + 1000 + t,
            metric,
            cv_workers,
        )
        if mean_score > best_score:
            best_score = mean_score
            best_config = cfg
        rows.append({
            'iter': t + 1,
            'action': 'G',
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': best_score,
            'config': json.dumps(cfg),
        })
    return SearchResult(best_config=best_config, best_score=best_score, history=pd.DataFrame(rows))


class _TPEProposer:
    """Optuna TPE sampler driven through ask/tell, used for SimOpt-HPO's search phase."""

    def __init__(self, space: SearchSpace, seed: int):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self.dists = {}
        for k, spec in space.items():
            if isinstance(spec, FloatParam):
                self.dists[k] = optuna.distributions.FloatDistribution(spec.low, spec.high, log=spec.log)
            elif isinstance(spec, IntParam):
                self.dists[k] = optuna.distributions.IntDistribution(spec.low, spec.high)
            else:
                self.dists[k] = optuna.distributions.CategoricalDistribution(list(spec.choices))
        self.study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))

    def ask(self) -> Tuple[Any, Dict[str, Any]]:
        trial = self.study.ask(self.dists)
        return trial, dict(trial.params)

    def tell(self, trial, value: float) -> None:
        self.study.tell(trial, float(value))

    def add(self, cfg: Dict[str, Any], value: float) -> None:
        params = {k: _to_builtin(v) for k, v in cfg.items()}
        self.study.add_trial(self._optuna.trial.create_trial(params=params, distributions=self.dists, value=float(value)))


def run_optuna_tpe(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    cv_workers: int = 1,
) -> SearchResult:
    import optuna
    sampler = optuna.samplers.TPESampler(seed=seed)
    rows = []
    best_score = -np.inf

    def objective(trial):
        nonlocal best_score
        cfg = {}
        for k, spec in space.items():
            if isinstance(spec, FloatParam):
                cfg[k] = trial.suggest_float(k, spec.low, spec.high, log=spec.log)
            elif isinstance(spec, IntParam):
                cfg[k] = trial.suggest_int(k, spec.low, spec.high)
            elif isinstance(spec, CategoricalParam):
                cfg[k] = trial.suggest_categorical(k, spec.choices)
        mean_score, std_score, _ = crossval_score(
            estimator_builder,
            cfg,
            X,
            y,
            inner_splits,
            inner_repeats,
            seed + 3000 + trial.number,
            metric,
            cv_workers,
        )
        best_score = max(best_score, mean_score)
        rows.append({
            'iter': trial.number + 1,
            'action': 'TPE',
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': best_score,
            'config': json.dumps(cfg),
        })
        return mean_score

    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_iter, show_progress_bar=False)
    return SearchResult(best_config=study.best_params, best_score=float(study.best_value), history=pd.DataFrame(rows))


def _search_space_to_configspace(space: SearchSpace, seed: int):
    import ConfigSpace as CS
    import ConfigSpace.hyperparameters as CSH

    cs = CS.ConfigurationSpace(seed=seed)
    for name, spec in space.items():
        if isinstance(spec, FloatParam):
            hp = CSH.UniformFloatHyperparameter(name, lower=float(spec.low), upper=float(spec.high), log=bool(spec.log))
        elif isinstance(spec, IntParam):
            hp = CSH.UniformIntegerHyperparameter(name, lower=int(spec.low), upper=int(spec.high), log=False)
        elif isinstance(spec, CategoricalParam):
            hp = CSH.CategoricalHyperparameter(name, choices=list(spec.choices))
        else:
            raise ValueError(f'Unsupported hyperparameter spec for {name}: {type(spec)}')
        cs.add_hyperparameter(hp)
    return cs


def _history_from_runhistory(runhistory, action: str, include_budget: bool = False) -> Tuple[pd.DataFrame, float]:
    """Rebuild a search-history frame from a SMAC RunHistory.

    This is robust to parallel (dask) evaluation, where the target-function
    closure runs in separate workers and cannot accumulate rows in-process.
    """
    records = []
    for trial_key, trial_value in runhistory.items():
        status_name = getattr(trial_value.status, 'name', str(trial_value.status)).upper()
        if status_name != 'SUCCESS':
            continue
        cost = trial_value.cost
        if isinstance(cost, (list, tuple)):
            cost = cost[0]
        config = runhistory.get_config(trial_key.config_id)
        cfg = {k: _to_builtin(v) for k, v in config.get_dictionary().items()}
        records.append({
            'endtime': float(trial_value.endtime or 0.0),
            'score_mean': -float(cost),
            'budget': float(trial_key.budget) if trial_key.budget is not None else np.nan,
            'config': json.dumps(cfg),
        })

    records.sort(key=lambda r: r['endtime'])
    rows = []
    best = -np.inf
    for i, rec in enumerate(records, start=1):
        best = max(best, rec['score_mean'])
        row = {
            'iter': i,
            'action': action,
            'score_mean': rec['score_mean'],
            'score_std': np.nan,
            'best_so_far': best,
        }
        if include_budget:
            row['budget'] = rec['budget']
        row['config'] = rec['config']
        rows.append(row)
    return pd.DataFrame(rows), (best if np.isfinite(best) else -np.inf)


def _smac_target_function(
    config,
    seed: int = 0,
    budget: float | None = None,
    *,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    X,
    y,
    inner_splits: int,
    inner_repeats: int,
    metric: str,
    cv_workers: int,
) -> float:
    """Top-level (picklable) SMAC/BOHB trial evaluation.

    Defined at module scope rather than as a local closure so it can be
    serialized to dask workers when SMAC evaluates trials in parallel
    (``n_workers > 1``). SMAC pickles the target with the standard ``pickle``
    module, which cannot serialize local closures, so a closure raises
    ``PicklingError`` on the parallel path. SMAC also introspects the target via
    ``inspect.signature`` and reads ``__code__`` for run metadata; wrapping this
    function in ``functools.partial`` (see :func:`_make_smac_target`) keeps it
    both picklable and introspectable, which SMAC special-cases.

    The optional ``budget`` lets the same target serve both the single-fidelity
    (``HyperparameterOptimizationFacade``) and multi-fidelity
    (``MultiFidelityFacade``/BOHB) facades; when provided it is interpreted as
    the number of CV repeats for that trial.
    """
    cfg = {k: _to_builtin(v) for k, v in config.items()}
    repeats = max(1, int(round(budget))) if budget is not None else max(1, int(inner_repeats))
    mean_score, _, _ = crossval_score(
        estimator_builder,
        cfg,
        X,
        y,
        n_splits=inner_splits,
        repeats=repeats,
        base_seed=seed,
        metric=metric,
        cv_workers=cv_workers,
    )
    return -mean_score


def _make_smac_target(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    X,
    y,
    inner_splits: int,
    inner_repeats: int,
    metric: str,
    cv_workers: int,
):
    """Build a picklable SMAC/BOHB target function.

    Returns a ``functools.partial`` over the module-level
    :func:`_smac_target_function`. Using ``partial`` (rather than a closure or a
    callable instance) keeps the target both picklable for dask workers and
    introspectable by SMAC, which special-cases ``partial`` when reading the
    target's ``__code__`` metadata.
    """
    return partial(
        _smac_target_function,
        estimator_builder=estimator_builder,
        X=X,
        y=y,
        inner_splits=inner_splits,
        inner_repeats=inner_repeats,
        metric=metric,
        cv_workers=cv_workers,
    )


def run_smac3(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    output_root: Optional[Path] = None,
    run_name: Optional[str] = None,
    cv_workers: int = 1,
    n_workers: int = 1,
    walltime_limit: Optional[float] = None,
    trial_walltime_limit: Optional[float] = None,
) -> SearchResult:
    try:
        from smac import HyperparameterOptimizationFacade, Scenario
    except ImportError:
        from smac.facade.hyperparameter_optimization_facade import HyperparameterOptimizationFacade
        from smac.scenario.scenario import Scenario

    cs = _search_space_to_configspace(space, seed=seed)
    # When SMAC evaluates trials in parallel (dask workers), keep each trial's
    # cross-validation serial so the worker pools do not oversubscribe cores.
    effective_cv_workers = 1 if (n_workers and n_workers > 1) else cv_workers

    objective = _make_smac_target(
        estimator_builder, X, y, inner_splits, inner_repeats, metric, effective_cv_workers,
    )

    scenario_kwargs = {
        'deterministic': False,
        'n_trials': n_iter,
        'seed': seed,
    }
    if n_workers and n_workers > 1:
        scenario_kwargs['n_workers'] = int(n_workers)
    if walltime_limit is not None:
        scenario_kwargs['walltime_limit'] = float(walltime_limit)
    if trial_walltime_limit is not None:
        scenario_kwargs['trial_walltime_limit'] = float(trial_walltime_limit)
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)
        target = _slugify(run_name or f'smac3_seed_{seed}')
        scenario_kwargs['output_directory'] = output_root / target
    scenario = Scenario(cs, **scenario_kwargs)
    fac = HyperparameterOptimizationFacade(scenario, objective, overwrite=True)
    incumbent = fac.optimize()
    if isinstance(incumbent, list):
        incumbent = incumbent[0]
    history, best_score = _history_from_runhistory(fac.runhistory, 'SMAC3')
    best_config = {k: _to_builtin(v) for k, v in incumbent.get_dictionary().items()}
    return SearchResult(best_config=best_config, best_score=best_score, history=history)


def run_bohb(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    output_root: Optional[Path] = None,
    run_name: Optional[str] = None,
    cv_workers: int = 1,
    n_workers: int = 1,
    walltime_limit: Optional[float] = None,
    trial_walltime_limit: Optional[float] = None,
) -> SearchResult:
    try:
        from smac import MultiFidelityFacade, Scenario
    except ImportError:
        from smac.facade.multi_fidelity_facade import MultiFidelityFacade
        from smac.scenario.scenario import Scenario

    cs = _search_space_to_configspace(space, seed=seed)
    max_budget = max(1, int(inner_repeats))
    # Parallel (dask) trials must not also fan out CV folds onto threads.
    effective_cv_workers = 1 if (n_workers and n_workers > 1) else cv_workers

    objective = _make_smac_target(
        estimator_builder, X, y, inner_splits, inner_repeats, metric, effective_cv_workers,
    )

    scenario_kwargs = {
        'deterministic': False,
        'n_trials': n_iter,
        'seed': seed,
        'min_budget': 1,
        'max_budget': max_budget,
    }
    if n_workers and n_workers > 1:
        scenario_kwargs['n_workers'] = int(n_workers)
    if walltime_limit is not None:
        scenario_kwargs['walltime_limit'] = float(walltime_limit)
    if trial_walltime_limit is not None:
        scenario_kwargs['trial_walltime_limit'] = float(trial_walltime_limit)
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)
        target = _slugify(run_name or f'bohb_seed_{seed}')
        scenario_kwargs['output_directory'] = output_root / target
    scenario = Scenario(cs, **scenario_kwargs)
    fac = MultiFidelityFacade(scenario, objective, overwrite=True)
    incumbent = fac.optimize()
    if isinstance(incumbent, list):
        incumbent = incumbent[0]
    history, best_score = _history_from_runhistory(fac.runhistory, 'BOHB', include_budget=True)
    best_config = {k: _to_builtin(v) for k, v in incumbent.get_dictionary().items()}
    return SearchResult(best_config=best_config, best_score=best_score, history=history)


def run_dehb(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    cv_workers: int = 1,
) -> SearchResult:
    import shutil
    import tempfile

    from dehb import DEHB

    cs = _search_space_to_configspace(space, seed=seed)
    rows = []
    best_score = -np.inf
    best_config = None
    target_repeats = max(1, int(inner_repeats))
    min_budget = 1
    max_budget = max(2, target_repeats)

    def objective(config, fidelity=None):  # DEHB passes the budget as `fidelity`
        nonlocal best_score, best_config
        cfg = {k: _to_builtin(v) for k, v in config.items()}
        if fidelity is None:
            repeats = target_repeats
        else:
            repeats = min(target_repeats, max(1, int(round(fidelity))))
        mean_score, std_score, _ = crossval_score(
            estimator_builder,
            cfg,
            X,
            y,
            n_splits=inner_splits,
            repeats=repeats,
            base_seed=seed + len(rows),
            metric=metric,
            cv_workers=cv_workers,
        )
        if mean_score > best_score:
            best_score = mean_score
            best_config = cfg
        rows.append({
            'iter': len(rows) + 1,
            'action': 'DEHB',
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': best_score,
            'budget': float(fidelity) if fidelity is not None else np.nan,
            'config': json.dumps(cfg),
        })
        # DEHB minimizes fitness.
        return {'fitness': -mean_score, 'cost': 1.0, 'info': {'std_score': std_score}}

    output_path = tempfile.mkdtemp(prefix='dehb_')
    dehb = DEHB(
        f=objective,
        cs=cs,
        min_fidelity=min_budget,
        max_fidelity=max_budget,
        n_workers=1,
        output_path=output_path,
        seed=seed,
    )
    try:
        dehb.run(fevals=n_iter, verbose=False)
    finally:
        shutil.rmtree(output_path, ignore_errors=True)
    if best_config is None:
        raise RuntimeError('DEHB did not evaluate any configuration.')
    return SearchResult(best_config=best_config, best_score=best_score, history=pd.DataFrame(rows))


def run_simopt_hpo(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    race_frac: float = 0.2,
    n_contenders: int = 3,
    uniform_global_prob: float = 0.1,
    cv_workers: int = 1,
) -> SearchResult:
    """SimOpt-HPO: TPE search, then a replication race among the finalists.

    Search phase (the first ``round((1 - race_frac) * n_iter)`` evaluations): every new
    configuration is proposed by Optuna's TPE, except with probability
    ``uniform_global_prob``, when it is drawn from the base distribution, so every
    configuration keeps positive probability. Every search evaluation is told to TPE.

    Race phase (the rest of the budget): the ``n_contenders`` configurations with the
    highest pooled mean are the finalists, and the least-replicated of them is
    re-evaluated on a fresh, independent partition with fresh training seeds.

    Returns the configuration with the highest pooled mean over all its evaluations,
    and that pooled mean as ``best_score``. The history's ``action`` column is ``'T'``
    (TPE proposal), ``'G'`` (uniform draw) or ``'R'`` (race replication).
    """
    rng = np.random.default_rng(seed)
    tpe = _TPEProposer(space, seed)
    n_search = max(1, int(round((1.0 - race_frac) * n_iter)))
    archive: Dict[str, Dict[str, Any]] = {}
    rows = []

    def _evaluate(cfg, eval_seed):
        mean_score, std_score, fold_scores = crossval_score(
            estimator_builder, cfg, X, y, inner_splits, inner_repeats, eval_seed, metric, cv_workers,
        )
        key = config_to_key(cfg)
        entry = archive.setdefault(key, {'config': cfg, 'scores': [], 'n': 0})
        entry['scores'].extend(fold_scores)
        entry['n'] += 1
        entry['mean'] = float(np.mean(entry['scores']))
        return key, mean_score, std_score

    for t in range(1, n_iter + 1):
        if t <= n_search:
            if rng.random() < uniform_global_prob:
                action, trial, cfg = 'G', None, sample_global(space, rng)
            else:
                action = 'T'
                trial, cfg = tpe.ask()
            is_new = config_to_key(cfg) not in archive
            _, mean_score, std_score = _evaluate(cfg, seed + 3000 + t)
            if trial is not None:
                tpe.tell(trial, mean_score)
            elif is_new:
                tpe.add(cfg, mean_score)
        else:
            action = 'R'
            contenders = sorted(archive, key=lambda k: archive[k]['mean'], reverse=True)[:n_contenders]
            key = min(contenders, key=lambda k: (archive[k]['n'], -archive[k]['mean']))
            _, mean_score, std_score = _evaluate(archive[key]['config'], seed + 1_000_000 + 10_000 * t)

        incumbent = max(archive, key=lambda k: archive[k]['mean'])
        rows.append({
            'iter': t,
            'action': action,
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': archive[incumbent]['mean'],
            'config': json.dumps(cfg if action != 'R' else archive[key]['config']),
        })

    best = archive[max(archive, key=lambda k: archive[k]['mean'])]
    return SearchResult(best_config=best['config'], best_score=best['mean'], history=pd.DataFrame(rows))


def run_search_method(
    method: str,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int,
    inner_splits: int,
    inner_repeats: int,
    seed: int,
    metric: str,
    smac_output_root: Optional[Path] = None,
    run_name: Optional[str] = None,
    cv_workers: int = 1,
    smac_n_workers: Optional[int] = None,
    smac_walltime_limit: Optional[float] = None,
    smac_trial_walltime_limit: Optional[float] = None,
) -> SearchResult:
    if method == 'simopt_hpo':
        return run_simopt_hpo(
            estimator_builder, space, X, y, n_iter=n_iter, inner_splits=inner_splits,
            inner_repeats=inner_repeats, seed=seed, metric=metric, cv_workers=cv_workers,
        )
    if method == 'random_search':
        return run_random_search(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            cv_workers=cv_workers,
        )
    if method == 'optuna_tpe':
        return run_optuna_tpe(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            cv_workers=cv_workers,
        )
    if method == 'smac3':
        return run_smac3(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            output_root=smac_output_root,
            run_name=run_name,
            cv_workers=cv_workers,
            n_workers=(smac_n_workers if smac_n_workers is not None else 1),
            walltime_limit=smac_walltime_limit,
            trial_walltime_limit=smac_trial_walltime_limit,
        )
    if method == 'bohb':
        return run_bohb(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            output_root=smac_output_root,
            run_name=run_name,
            cv_workers=cv_workers,
            n_workers=(smac_n_workers if smac_n_workers is not None else 1),
            walltime_limit=smac_walltime_limit,
            trial_walltime_limit=smac_trial_walltime_limit,
        )
    if method == 'dehb':
        return run_dehb(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            cv_workers=cv_workers,
        )
    raise ValueError(f'Unknown method: {method}')


def nested_cv_benchmark(
    X,
    y,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    methods: List[str],
    outer_splits: int = 5,
    inner_splits: int = 3,
    n_iter: int = 30,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    label: str = 'dataset',
    output_dir: Optional[Path] = None,
    cv_workers: int = 1,
    smac_n_workers: Optional[int] = None,
    smac_walltime_limit: Optional[float] = None,
    smac_trial_walltime_limit: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    outer = _kfold(metric, y, outer_splits, seed)
    smac_output_root = (output_dir / 'checkpoints' / 'smac3_output') if output_dir is not None else None
    if smac_output_root is not None:
        smac_output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_results_path, checkpoint_history_path = _resolve_checkpoint_paths(output_dir, 'nested_cv', label)

    existing_results = _load_checkpoint_frame(checkpoint_results_path, {'fold', 'method'})
    if not existing_results.empty:
        existing_results = existing_results.loc[existing_results['method'].isin(methods)].copy()
        existing_results['fold'] = pd.to_numeric(existing_results['fold'], errors='coerce')
        existing_results = existing_results.loc[existing_results['fold'].between(1, outer_splits)].copy()
        existing_results['fold'] = existing_results['fold'].astype(int)

    existing_history = _load_checkpoint_frame(checkpoint_history_path, {'fold', 'method'})
    if not existing_history.empty:
        existing_history = existing_history.loc[existing_history['method'].isin(methods)].copy()
        existing_history['fold'] = pd.to_numeric(existing_history['fold'], errors='coerce')
        existing_history = existing_history.loc[existing_history['fold'].between(1, outer_splits)].copy()
        existing_history['fold'] = existing_history['fold'].astype(int)

    completed_pairs = set()
    if not existing_results.empty:
        completed_pairs = {
            (int(fold), method)
            for fold, method in existing_results[['fold', 'method']].drop_duplicates().itertuples(index=False, name=None)
        }
        log.info(
            f'Loaded nested-CV checkpoint for dataset={label}. '
            f'Completed fold/method pairs to reuse: {len(completed_pairs)}'
        )

    all_rows = existing_results.to_dict('records') if not existing_results.empty else []
    histories = [existing_history] if not existing_history.empty else []

    for fold_id, (tr, te) in enumerate(outer.split(X, y), start=1):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for method in methods:
            if (fold_id, method) in completed_pairs:
                log.info(
                    f'Skipping nested-CV run from checkpoint: dataset={label} | fold={fold_id} | method={method}'
                )
                continue

            log.info(f'Starting nested-CV run: dataset={label} | fold={fold_id} | method={method}')
            res = run_search_method(
                method=method,
                estimator_builder=estimator_builder,
                space=space,
                X=Xtr,
                y=ytr,
                n_iter=n_iter,
                inner_splits=inner_splits,
                inner_repeats=inner_repeats,
                seed=seed + fold_id,
                metric=metric,
                smac_output_root=smac_output_root,
                run_name=f'{label}__nested_fold_{fold_id}__{method}',
                cv_workers=cv_workers,
                smac_n_workers=smac_n_workers,
                smac_walltime_limit=smac_walltime_limit,
                smac_trial_walltime_limit=smac_trial_walltime_limit,
            )
            est = estimator_builder(res.best_config, seed + 9000 + fold_id)
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            all_rows.append({
                'dataset': label,
                'fold': fold_id,
                'method': method,
                'inner_best_score': res.best_score,
                **_test_scores(metric, yte, pred),
                'best_config': json.dumps(res.best_config),
            })
            h = res.history.copy()
            h['dataset'] = label
            h['fold'] = fold_id
            h['method'] = method
            histories.append(h)
            completed_pairs.add((fold_id, method))

            log.info(
                f'Finished nested-CV run: dataset={label} | fold={fold_id} | method={method} | '
                f'inner_best_score={res.best_score:.6f} | '
                f'test_score={all_rows[-1]["test_score"]:.6f}'
            )

            _persist_checkpoint_frames(all_rows, histories, checkpoint_results_path, checkpoint_history_path)

    results = pd.DataFrame(all_rows)
    hist = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    return results, hist


def repeated_holdout_benchmark(
    X,
    y,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    methods: List[str],
    n_repeats: int = 5,
    test_size: float = 0.2,
    inner_splits: int = 3,
    n_iter: int = 30,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    label: str = 'dataset',
    output_dir: Optional[Path] = None,
    cv_workers: int = 1,
    smac_n_workers: Optional[int] = None,
    smac_walltime_limit: Optional[float] = None,
    smac_trial_walltime_limit: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    splitter_cls = StratifiedShuffleSplit if _is_stratifiable(metric, y) else ShuffleSplit
    splitter = splitter_cls(n_splits=n_repeats, test_size=test_size, random_state=seed)
    smac_output_root = (output_dir / 'checkpoints' / 'smac3_output') if output_dir is not None else None
    if smac_output_root is not None:
        smac_output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_results_path, checkpoint_history_path = _resolve_checkpoint_paths(output_dir, 'holdout', label)

    existing_results = _load_checkpoint_frame(checkpoint_results_path, {'repeat', 'method'})
    if not existing_results.empty:
        existing_results = existing_results.loc[existing_results['method'].isin(methods)].copy()
        existing_results['repeat'] = pd.to_numeric(existing_results['repeat'], errors='coerce')
        existing_results = existing_results.loc[existing_results['repeat'].between(1, n_repeats)].copy()
        existing_results['repeat'] = existing_results['repeat'].astype(int)

    existing_history = _load_checkpoint_frame(checkpoint_history_path, {'repeat', 'method'})
    if not existing_history.empty:
        existing_history = existing_history.loc[existing_history['method'].isin(methods)].copy()
        existing_history['repeat'] = pd.to_numeric(existing_history['repeat'], errors='coerce')
        existing_history = existing_history.loc[existing_history['repeat'].between(1, n_repeats)].copy()
        existing_history['repeat'] = existing_history['repeat'].astype(int)

    completed_pairs = set()
    if not existing_results.empty:
        completed_pairs = {
            (int(repeat), method)
            for repeat, method in existing_results[['repeat', 'method']].drop_duplicates().itertuples(index=False, name=None)
        }
        log.info(
            f'Loaded holdout checkpoint for dataset={label}. '
            f'Completed repeat/method pairs to reuse: {len(completed_pairs)}'
        )

    all_rows = existing_results.to_dict('records') if not existing_results.empty else []
    histories = [existing_history] if not existing_history.empty else []

    for rep, (tr, te) in enumerate(splitter.split(X, y), start=1):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for method in methods:
            if (rep, method) in completed_pairs:
                log.info(
                    f'Skipping holdout run from checkpoint: dataset={label} | repeat={rep} | method={method}'
                )
                continue

            log.info(f'Starting holdout run: dataset={label} | repeat={rep} | method={method}')
            res = run_search_method(
                method=method,
                estimator_builder=estimator_builder,
                space=space,
                X=Xtr,
                y=ytr,
                n_iter=n_iter,
                inner_splits=inner_splits,
                inner_repeats=inner_repeats,
                seed=seed + rep,
                metric=metric,
                smac_output_root=smac_output_root,
                run_name=f'{label}__holdout_repeat_{rep}__{method}',
                cv_workers=cv_workers,
                smac_n_workers=smac_n_workers,
                smac_walltime_limit=smac_walltime_limit,
                smac_trial_walltime_limit=smac_trial_walltime_limit,
            )
            est = estimator_builder(res.best_config, seed + 11000 + rep)
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            all_rows.append({
                'dataset': label,
                'repeat': rep,
                'method': method,
                'inner_best_score': res.best_score,
                **_test_scores(metric, yte, pred),
                'best_config': json.dumps(res.best_config),
            })
            h = res.history.copy()
            h['dataset'] = label
            h['repeat'] = rep
            h['method'] = method
            histories.append(h)
            completed_pairs.add((rep, method))

            log.info(
                f'Finished holdout run: dataset={label} | repeat={rep} | method={method} | '
                f'inner_best_score={res.best_score:.6f} | '
                f'test_score={all_rows[-1]["test_score"]:.6f}'
            )

            _persist_checkpoint_frames(all_rows, histories, checkpoint_results_path, checkpoint_history_path)

    results = pd.DataFrame(all_rows)
    hist = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    return results, hist


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    group_cols = ['dataset', 'method']
    metric_cols = [c for c in results.columns if c.startswith('test_') or c == 'inner_best_score']
    out = results.groupby(group_cols)[metric_cols].agg(['mean', 'std']).reset_index()
    out.columns = ['_'.join([c for c in col if c]) for col in out.columns.to_flat_index()]
    return out


def svc_builder(config: Dict[str, Any], seed: int):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(
            C=float(config['C']),
            gamma=float(config['gamma']),
            kernel=config['kernel'],
            random_state=seed,
        ))
    ])


def cuml_svc_builder(config: Dict[str, Any], seed: int):
    """GPU SVC builder backed by RAPIDS cuML (drop-in for :func:`svc_builder`).

    This is an OPTIONAL alternative for users with a CUDA GPU and a RAPIDS
    install. It mirrors the ``(config, seed) -> sklearn-compatible estimator``
    contract so it can be passed as ``estimator_builder`` to the benchmark
    drivers (e.g. ``nested_cv_benchmark(..., estimator_builder=cuml_svc_builder)``).

    Caveats:
      * Requires ``cuml`` (RAPIDS) + a compatible CUDA toolkit. ``cuml`` is NOT
        a project dependency and is imported lazily here; if it is missing this
        raises a clear ``ImportError``.
      * A 2 GB card (e.g. T400) limits problem size: cuML SVC holds the kernel
        working set on-device, so very large/high-dimensional folds may OOM.
        It is most useful for the larger datasets (e.g. letter_recognition,
        magic_gamma_telescope) where the GPU kernel solver outpaces libsvm; for
        small datasets the host<->device transfer overhead can make it slower
        than the CPU :func:`svc_builder`.
      * ``StandardScaler`` runs on CPU (numpy); only the SVM fit/predict is on
        GPU. cuML SVC is deterministic, so ``seed`` is accepted but unused.
    """
    try:
        from cuml.svm import SVC as cuSVC
    except ImportError as exc:  # pragma: no cover - optional GPU dependency
        raise ImportError(
            'cuml_svc_builder requires RAPIDS cuML (cuml.svm.SVC). Install RAPIDS '
            'for your CUDA version (https://docs.rapids.ai/install) or use the CPU '
            'svc_builder instead.'
        ) from exc
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svc', cuSVC(
            C=float(config['C']),
            gamma=float(config['gamma']),
            kernel=config['kernel'],
        ))
    ])


def mlp_builder(config: Dict[str, Any], seed: int):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    hidden = tuple([int(config['hidden_units'])] * int(config['n_layers']))
    return Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=hidden,
            learning_rate_init=float(config['learning_rate_init']),
            batch_size=int(config['batch_size']),
            alpha=float(config['alpha']),
            activation=config['activation'],
            solver='adam',
            max_iter=150,
            early_stopping=True,
            random_state=seed,
        ))
    ])


SVM_MAX_ITER = 1_000_000


def _build_estimator(config: Dict[str, Any], seed: int, *, model: str, task: str):
    """Estimator for ``model`` in ``{'svm', 'mlp', 'gbm'}`` and a task type from ``config.TASKS``.

    Inputs are standardized for SVM and MLP. Regression targets are standardized for SVM
    and MLP. SVM and gradient boosting fit one model per output on multi-output tasks;
    the MLP handles multiple outputs natively.
    """
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, SVR

    regression = task in ('regression', 'multitarget_regression')
    multi = task in ('multitarget_regression', 'multilabel_classification')

    if model == 'svm':
        common = dict(C=float(config['C']), gamma=float(config['gamma']), kernel=config['kernel'],
                      max_iter=SVM_MAX_ITER)
        if regression:
            est = SVR(epsilon=float(config['epsilon']), **common)
        else:
            est = SVC(random_state=seed, **common)
        scale_inputs = True
    elif model == 'mlp':
        common = dict(
            hidden_layer_sizes=tuple([int(config['hidden_units'])] * int(config['n_layers'])),
            learning_rate_init=float(config['learning_rate_init']),
            batch_size=int(config['batch_size']),
            alpha=float(config['alpha']),
            activation=config['activation'],
            solver='adam', max_iter=150, early_stopping=True, random_state=seed,
        )
        est = MLPRegressor(**common) if regression else MLPClassifier(**common)
        multi = False  # native multi-output
        scale_inputs = True
    elif model == 'gbm':
        common = dict(
            learning_rate=float(config['learning_rate']),
            max_iter=int(config['max_iter']),
            max_leaf_nodes=int(config['max_leaf_nodes']),
            min_samples_leaf=int(config['min_samples_leaf']),
            l2_regularization=float(config['l2_regularization']),
            max_features=float(config['max_features']),
            early_stopping=False, random_state=seed,
        )
        est = HistGradientBoostingRegressor(**common) if regression else HistGradientBoostingClassifier(**common)
        scale_inputs = False
    else:
        raise ValueError(f'Unknown model: {model!r}')

    if multi:
        est = MultiOutputRegressor(est) if regression else MultiOutputClassifier(est)
    if scale_inputs:
        est = Pipeline([('scaler', StandardScaler()), ('model', est)])
    if regression and model in ('svm', 'mlp'):
        est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
    return est


def make_builder(model: str, task: str) -> Callable[[Dict[str, Any], int], Any]:
    """Picklable ``(config, seed) -> estimator`` builder for a model family and task type."""
    return partial(_build_estimator, model=model, task=task)
