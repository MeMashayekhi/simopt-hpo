
import json
import logging
import math
import re
from collections import deque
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


def sample_from_spec(spec: 'FloatParam | IntParam | CategoricalParam', rng: np.random.Generator, center=None, frac: float = 0.15):
    if isinstance(spec, FloatParam):
        low, high = spec.low, spec.high
        if center is None:
            if spec.log:
                return float(np.exp(rng.uniform(np.log(low), np.log(high))))
            return float(rng.uniform(low, high))
        span = (np.log(high) - np.log(low)) if spec.log else (high - low)
        if spec.log:
            c = np.log(float(center))
            lo = max(np.log(low), c - frac * span)
            hi = min(np.log(high), c + frac * span)
            return float(np.exp(rng.uniform(lo, hi)))
        lo = max(low, float(center) - frac * span)
        hi = min(high, float(center) + frac * span)
        return float(rng.uniform(lo, hi))
    if isinstance(spec, IntParam):
        low, high = spec.low, spec.high
        if center is None:
            return int(rng.integers(low, high + 1))
        span = high - low
        lo = max(low, int(round(center - frac * span)))
        hi = min(high, int(round(center + frac * span)))
        return int(rng.integers(lo, hi + 1))
    if isinstance(spec, CategoricalParam):
        choices = spec.choices
        if center is not None and center in choices and rng.random() < 0.5:
            return center
        return rng.choice(choices).item() if hasattr(rng.choice(choices), 'item') else rng.choice(choices)
    raise ValueError(f'Unknown spec type: {type(spec)}')


def sample_global(space: SearchSpace, rng: np.random.Generator) -> Dict[str, Any]:
    return {k: sample_from_spec(v, rng) for k, v in space.items()}


def sample_local(space: SearchSpace, incumbent: Dict[str, Any], rng: np.random.Generator, frac: float = 0.15):
    return {k: sample_from_spec(space[k], rng, center=incumbent[k], frac=frac) for k in space}


def build_choice_space(space: SearchSpace, elite: List[Dict[str, Any]]) -> SearchSpace:
    if not elite:
        return space
    out: Dict[str, Any] = {}
    for k, spec in space.items():
        vals = [e[k] for e in elite]
        if isinstance(spec, (FloatParam, IntParam)):
            arr = np.asarray(vals, dtype=float)
            lo = max(float(spec.low), float(np.quantile(arr, 0.2)))
            hi = min(float(spec.high), float(np.quantile(arr, 0.8)))
            if lo >= hi:
                lo, hi = float(spec.low), float(spec.high)
            if isinstance(spec, IntParam):
                out[k] = IntParam(low=int(np.floor(lo)), high=int(np.ceil(hi)))
            else:
                out[k] = FloatParam(low=float(lo), high=float(hi), log=spec.log)
        else:
            counts = pd.Series(vals).value_counts()
            keep = list(counts.index[: max(1, math.ceil(len(counts) / 2))])
            out[k] = CategoricalParam(choices=keep)
    return SearchSpace(params=out)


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
    """Optuna TPE sampler driven through ask/tell, used as ASHET's global proposal."""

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


def run_adaptive_ashet(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    p0: Optional[Dict[str, float]] = None,
    min_prob: float = 0.05,
    local_frac: float = 0.15,
    burn_in: int = 5,
    reward_window: int = 8,
    elite_frac: float = 0.2,
    temperature: float = 0.2,
    cv_workers: int = 1,
    floor_schedule: str = 'constant',
    floor_scale: float = 0.1,
    global_proposal: str = 'uniform',
    uniform_global_prob: float = 0.2,
    crn: bool = False,
) -> SearchResult:
    """Adaptive ASHET search.

    ``floor_schedule`` controls the per-action probability floor:

    * ``'constant'`` (default): ``p_t(a) >= min_prob`` for all t (original behaviour).
    * ``'log'``: the decaying floor ``eps_t = min(0.2, floor_scale / log(t + 2))`` with the
      simplex projection ``p_t(a) = eps_t + (1 - 4 eps_t) * p~_t(a)``. Here
      ``eps_t -> 0`` while ``sum_t eps_t = infinity``.

    ``global_proposal`` controls how the global action G proposes a configuration:

    * ``'uniform'`` (default): a draw from the base distribution (original behaviour).
    * ``'tpe'``: after burn-in, G asks an Optuna TPE sampler for a configuration, except
      with probability ``uniform_global_prob``, when it draws from the base distribution
      instead. Every configuration therefore keeps positive global mass. The sampler is
      told the first score of every new configuration, whichever action proposed it.

    ``crn=True`` uses common random numbers: the first evaluation of every new
    configuration uses one shared inner CV partition and shared training seeds, so new
    configurations are compared on paired scores. Refinement (R) always uses a fresh,
    independent partition, so replications of a configuration stay independent.
    """
    if floor_schedule not in ('constant', 'log'):
        raise ValueError("floor_schedule must be 'constant' or 'log'")
    if global_proposal not in ('uniform', 'tpe'):
        raise ValueError("global_proposal must be 'uniform' or 'tpe'")
    if p0 is None:
        p0 = {'G': 0.45, 'L': 0.20, 'R': 0.15, 'C': 0.20}
    rng = np.random.default_rng(seed)
    archive = {}
    rewards = {a: deque([0.0], maxlen=reward_window) for a in ['G', 'L', 'R', 'C']}
    probs = p0.copy()
    rows = []
    incumbent_key = None
    tpe = _TPEProposer(space, seed) if global_proposal == 'tpe' else None

    for t in range(1, n_iter + 1):
        if len(archive) < burn_in or incumbent_key is None:
            action = 'G'
        else:
            p = np.array([probs[a] for a in ['G', 'L', 'R', 'C']], dtype=float)
            p = p / p.sum()
            action = rng.choice(['G', 'L', 'R', 'C'], p=p).item()

        tpe_trial = None
        if action == 'R' and incumbent_key is not None:
            cfg = archive[incumbent_key]['config']
        elif action == 'L' and incumbent_key is not None:
            cfg = sample_local(space, archive[incumbent_key]['config'], rng, frac=local_frac)
        elif action == 'C' and len(archive) >= burn_in:
            ranked = sorted(archive.values(), key=lambda z: z['mean'], reverse=True)
            m = max(1, int(np.ceil(elite_frac * len(ranked))))
            choice_space = build_choice_space(space, [z['config'] for z in ranked[:m]])
            cfg = sample_global(choice_space, rng)
        else:
            action = 'G'
            if tpe is not None and len(archive) >= burn_in and rng.random() >= uniform_global_prob:
                tpe_trial, cfg = tpe.ask()
            else:
                cfg = sample_global(space, rng)

        key = config_to_key(cfg)
        is_new = key not in archive
        if crn and is_new:
            eval_seed = seed + 2000  # one shared partition for every first evaluation
        elif crn:
            eval_seed = seed + 1_000_000 + 10_000 * t  # fresh partition for replications
        else:
            eval_seed = seed + 2000 + t

        prev_best = archive[incumbent_key]['mean'] if incumbent_key is not None else -np.inf
        mean_score, std_score, fold_scores = crossval_score(
            estimator_builder,
            cfg,
            X,
            y,
            inner_splits,
            inner_repeats,
            eval_seed,
            metric,
            cv_workers,
        )
        if not is_new:
            archive[key]['scores'].extend(fold_scores)
            archive[key]['mean'] = float(np.mean(archive[key]['scores']))
            archive[key]['std'] = float(np.std(archive[key]['scores']))
        else:
            archive[key] = {'config': cfg, 'scores': list(fold_scores), 'mean': mean_score, 'std': std_score}
        if tpe is not None:
            if tpe_trial is not None:
                tpe.tell(tpe_trial, mean_score)
            elif is_new:
                tpe.add(cfg, mean_score)

        incumbent_key = max(archive, key=lambda k: archive[k]['mean'])
        new_best = archive[incumbent_key]['mean']
        reward = max(0.0, new_best - (prev_best if np.isfinite(prev_best) else 0.0))
        rewards[action].append(reward)

        utility = np.array([np.mean(rewards[a]) for a in ['G', 'L', 'R', 'C']], dtype=float)
        utility = utility - utility.max()
        raw = np.exp(utility / max(temperature, 1e-6))
        raw = raw / raw.sum()
        if floor_schedule == 'log':
            eps = min(0.2, floor_scale / math.log(t + 2))
            raw = eps + (1.0 - 4.0 * eps) * raw
        else:
            raw = np.maximum(raw, min_prob)
            raw = raw / raw.sum()
        probs = {a: float(raw[i]) for i, a in enumerate(['G', 'L', 'R', 'C'])}

        rows.append({
            'iter': t,
            'action': action,
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': new_best,
            'pG': probs['G'],
            'pL': probs['L'],
            'pR': probs['R'],
            'pC': probs['C'],
            'config': json.dumps(cfg),
        })

    best = archive[incumbent_key]
    return SearchResult(best_config=best['config'], best_score=best['mean'], history=pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# ASHET v2: shrinkage incumbent, surrogate-screened proposals, racing refinement
# ---------------------------------------------------------------------------

_ACTIONS = ('G', 'L', 'R', 'C')


def _encode_config(space: SearchSpace, cfg: Dict[str, Any]) -> np.ndarray:
    """Map a configuration to [0, 1]^d (log scale where declared, one-hot categoricals)."""
    feats: List[float] = []
    for k, spec in space.items():
        v = cfg[k]
        if isinstance(spec, FloatParam):
            if spec.log:
                lo, hi, x = np.log(spec.low), np.log(spec.high), np.log(float(v))
            else:
                lo, hi, x = float(spec.low), float(spec.high), float(v)
            feats.append((x - lo) / (hi - lo) if hi > lo else 0.0)
        elif isinstance(spec, IntParam):
            feats.append((float(v) - spec.low) / max(1, spec.high - spec.low))
        else:
            feats.extend(1.0 if v == c else 0.0 for c in spec.choices)
    return np.asarray(feats, dtype=float)


def _posterior_means(archive: Dict[str, Dict[str, Any]], elite_frac: float) -> Dict[str, float]:
    """Empirical-Bayes posterior means of mu(h), one value per archive entry.

    Each evaluation of h contributes one block mean. The noise variance of a block
    mean is estimated from configurations with repeated evaluations when there are
    enough of them, otherwise from the within-evaluation fold variance. The normal
    prior is fitted to the elite (the contenders, where the winner's curse acts).
    As the number of evaluations of h grows the shrinkage vanishes, so the
    posterior mean is a consistent estimator of mu(h).
    """
    keys = list(archive)
    n = np.array([len(archive[k]['blocks']) for k in keys], dtype=float)
    m = np.array([float(np.mean(archive[k]['blocks'])) for k in keys])
    if len(keys) < 3:
        return dict(zip(keys, m))

    rep = [archive[k]['blocks'] for k in keys if len(archive[k]['blocks']) >= 2]
    df = sum(len(b) - 1 for b in rep)
    if df >= 3:
        sigma2 = sum(float(np.var(b, ddof=1)) * (len(b) - 1) for b in rep) / df
    else:
        fold_var = [float(np.var(archive[k]['scores'])) for k in keys]
        per_block = max(1, archive[keys[0]]['block_size'])
        sigma2 = float(np.median(fold_var)) / per_block
    sigma2 = max(sigma2, 1e-8)

    order = np.argsort(-m)
    n_elite = max(3, int(math.ceil(elite_frac * len(keys))))
    elite = order[:n_elite]
    mu0 = float(np.mean(m[elite]))
    tau2 = max(float(np.var(m[elite])) - sigma2 / float(np.mean(n[elite])), sigma2 / 4.0, 1e-8)

    w = tau2 / (tau2 + sigma2 / n)
    post = w * m + (1.0 - w) * mu0
    # Configurations far below the elite are not shrunk upward: the prior describes contenders only.
    post = np.where(m < np.min(m[elite]), m, post)
    return dict(zip(keys, post))


def _surrogate_pick(
    space: SearchSpace,
    archive: Dict[str, Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    rng: np.random.Generator,
    kappa: float,
) -> Dict[str, Any]:
    """Pick the candidate with the highest extra-trees UCB (mean + kappa * between-tree std)."""
    from sklearn.ensemble import ExtraTreesRegressor

    keys = list(archive)
    X = np.vstack([_encode_config(space, archive[k]['config']) for k in keys])
    y = np.array([float(np.mean(archive[k]['blocks'])) for k in keys])
    w = np.array([len(archive[k]['blocks']) for k in keys], dtype=float)
    model = ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=2, random_state=int(rng.integers(2**31 - 1)),
    )
    model.fit(X, y, sample_weight=w)
    Xc = np.vstack([_encode_config(space, c) for c in candidates])
    per_tree = np.stack([t.predict(Xc) for t in model.estimators_])
    acq = per_tree.mean(axis=0) + kappa * per_tree.std(axis=0)
    return candidates[int(np.argmax(acq))]


def run_ashet_v2(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: SearchSpace,
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    min_prob: float = 0.05,
    temperature: float = 0.25,
    reward_window: int = 8,
    burn_in: Optional[int] = None,
    local_frac: float = 0.15,
    elite_frac: float = 0.2,
    uniform_global_prob: float = 0.3,
    n_candidates: int = 128,
    kappa: float = 1.0,
    n_contenders: int = 3,
    cv_workers: int = 1,
) -> SearchResult:
    """ASHET v2.

    Same four actions and the same constant probability floor as
    :func:`run_adaptive_ashet` (so every action is still selected infinitely often),
    with four changes:

    * the incumbent is the arg-max of an empirical-Bayes posterior mean, not of the raw mean;
    * G, L and C draw ``n_candidates`` proposals from their region and evaluate the one an
      extra-trees surrogate rates best; with probability ``uniform_global_prob`` G instead
      evaluates a plain uniform draw, so every configuration keeps positive global mass;
    * R re-evaluates the least-replicated of the ``n_contenders`` best configurations;
    * rewards are binary and scale-free: a new configuration earns 1 if it enters the elite,
      a refinement earns 1 if it changes the identity of the incumbent.
    """
    rng = np.random.default_rng(seed)
    if burn_in is None:
        burn_in = max(5, len(space) + 2)
    archive: Dict[str, Dict[str, Any]] = {}
    rewards = {a: deque([0.5], maxlen=reward_window) for a in _ACTIONS}
    probs = np.full(4, 0.25)
    rows = []
    incumbent_key: Optional[str] = None
    post: Dict[str, float] = {}

    for t in range(1, n_iter + 1):
        if len(archive) < burn_in:
            action = 'G'
        else:
            action = _ACTIONS[int(rng.choice(4, p=probs))]

        guided = len(archive) >= burn_in
        if action == 'R':
            contenders = sorted(post, key=post.get, reverse=True)[:n_contenders]
            cfg = archive[min(contenders, key=lambda k: (len(archive[k]['blocks']), -post[k]))]['config']
        elif action == 'L':
            inc = archive[incumbent_key]['config']
            cands = [sample_local(space, inc, rng, frac=local_frac) for _ in range(n_candidates)]
            cfg = _surrogate_pick(space, archive, cands, rng, kappa)
        elif action == 'C':
            ranked = sorted(post, key=post.get, reverse=True)
            m = max(2, int(np.ceil(elite_frac * len(ranked))))
            choice_space = build_choice_space(space, [archive[k]['config'] for k in ranked[:m]])
            cands = [sample_global(choice_space, rng) for _ in range(n_candidates)]
            cfg = _surrogate_pick(space, archive, cands, rng, kappa)
        elif guided and rng.random() >= uniform_global_prob:
            cands = [sample_global(space, rng) for _ in range(n_candidates)]
            cfg = _surrogate_pick(space, archive, cands, rng, kappa)
        else:
            cfg = sample_global(space, rng)

        mean_score, std_score, fold_scores = crossval_score(
            estimator_builder, cfg, X, y, inner_splits, inner_repeats,
            seed + 2000 + t, metric, cv_workers,
        )
        key = config_to_key(cfg)
        is_new = key not in archive
        if is_new:
            archive[key] = {'config': cfg, 'scores': [], 'blocks': [], 'block_size': len(fold_scores)}
        archive[key]['scores'].extend(fold_scores)
        archive[key]['blocks'].append(mean_score)

        prev_incumbent = incumbent_key
        post = _posterior_means(archive, elite_frac)
        incumbent_key = max(post, key=post.get)

        if len(archive) > burn_in or action != 'G':
            if is_new:
                n_elite = max(1, int(math.ceil(elite_frac * len(post))))
                elite = set(sorted(post, key=post.get, reverse=True)[:n_elite])
                reward = 1.0 if key in elite else 0.0
            else:
                reward = 1.0 if incumbent_key != prev_incumbent else 0.0
            rewards[action].append(reward)

        utility = np.array([np.mean(rewards[a]) for a in _ACTIONS])
        raw = np.exp((utility - utility.max()) / max(temperature, 1e-6))
        raw = np.maximum(raw / raw.sum(), min_prob)
        probs = raw / raw.sum()

        rows.append({
            'iter': t,
            'action': action,
            'score_mean': mean_score,
            'score_std': std_score,
            'best_so_far': post[incumbent_key],
            'pG': probs[0], 'pL': probs[1], 'pR': probs[2], 'pC': probs[3],
            'config': json.dumps(cfg),
        })

    best = archive[incumbent_key]
    return SearchResult(best_config=best['config'], best_score=post[incumbent_key], history=pd.DataFrame(rows))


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

    def objective(config, budget=None):
        nonlocal best_score, best_config
        cfg = {k: _to_builtin(v) for k, v in config.items()}
        if budget is None:
            repeats = target_repeats
        else:
            repeats = min(target_repeats, max(1, int(round(budget))))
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
            'budget': float(budget) if budget is not None else np.nan,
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


def run_ashet_race(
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
    """Prototype: TPE search followed by a replication race among the finalists.

    Phase 1 (the first ``(1 - race_frac) * n_iter`` evaluations) proposes every new
    configuration with Optuna's TPE, except with probability ``uniform_global_prob``,
    when it draws from the base distribution (so every configuration keeps positive
    mass). Phase 2 spends the rest of the budget re-evaluating, on fresh independent
    partitions, the least-replicated of the ``n_contenders`` configurations with the
    highest pooled mean, and returns the one with the highest pooled mean at the end.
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


# Named ASHET variants: keyword overrides of run_adaptive_ashet's defaults.
ASHET_VARIANTS: Dict[str, Dict[str, Any]] = {
    'ashet_tpe_crn': {'global_proposal': 'tpe', 'crn': True},
    'ashet_tpe': {'global_proposal': 'tpe'},
    'ashet_crn': {'crn': True},
    'ashet_logfloor': {'floor_schedule': 'log'},
}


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
    adaptive_p0_global: Optional[float] = None,
    cv_workers: int = 1,
    smac_n_workers: Optional[int] = None,
    smac_walltime_limit: Optional[float] = None,
    smac_trial_walltime_limit: Optional[float] = None,
) -> SearchResult:
    if method == 'adaptive_ashet':
        p0 = None
        if adaptive_p0_global is not None:
            remaining = max(0.0, 1.0 - float(adaptive_p0_global))
            p0 = {
                'G': float(adaptive_p0_global),
                'L': remaining / 3.0,
                'R': remaining / 3.0,
                'C': remaining / 3.0,
            }
        return run_adaptive_ashet(
            estimator_builder,
            space,
            X,
            y,
            n_iter=n_iter,
            inner_splits=inner_splits,
            inner_repeats=inner_repeats,
            seed=seed,
            metric=metric,
            p0=p0,
            cv_workers=cv_workers,
        )
    if method in ASHET_VARIANTS:
        return run_adaptive_ashet(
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
            **ASHET_VARIANTS[method],
        )
    if method == 'ashet_race':
        return run_ashet_race(
            estimator_builder, space, X, y, n_iter=n_iter, inner_splits=inner_splits,
            inner_repeats=inner_repeats, seed=seed, metric=metric, cv_workers=cv_workers,
        )
    if method == 'ashet_v2':
        return run_ashet_v2(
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
    adaptive_p0_global: Optional[float] = None,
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
                adaptive_p0_global=adaptive_p0_global,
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
    adaptive_p0_global: Optional[float] = None,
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
                adaptive_p0_global=adaptive_p0_global,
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
