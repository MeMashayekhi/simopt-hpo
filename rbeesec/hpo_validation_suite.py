
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def _to_builtin(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def config_to_key(config: Dict[str, Any]) -> str:
    return json.dumps({k: _to_builtin(v) for k, v in sorted(config.items())}, sort_keys=True)


def sample_from_spec(spec: Dict[str, Any], rng: np.random.Generator, center=None, frac: float = 0.15):
    t = spec['type']
    if t == 'float':
        low, high = float(spec['low']), float(spec['high'])
        if center is None:
            if spec.get('log', False):
                return float(np.exp(rng.uniform(np.log(low), np.log(high))))
            return float(rng.uniform(low, high))
        span = (np.log(high) - np.log(low)) if spec.get('log', False) else (high - low)
        if spec.get('log', False):
            c = np.log(float(center))
            lo = max(np.log(low), c - frac * span)
            hi = min(np.log(high), c + frac * span)
            return float(np.exp(rng.uniform(lo, hi)))
        lo = max(low, float(center) - frac * span)
        hi = min(high, float(center) + frac * span)
        return float(rng.uniform(lo, hi))
    if t == 'int':
        low, high = int(spec['low']), int(spec['high'])
        if center is None:
            return int(rng.integers(low, high + 1))
        span = high - low
        lo = max(low, int(round(center - frac * span)))
        hi = min(high, int(round(center + frac * span)))
        return int(rng.integers(lo, hi + 1))
    if t == 'categorical':
        choices = spec['choices']
        if center is not None and center in choices and rng.random() < 0.5:
            return center
        return rng.choice(choices).item() if hasattr(rng.choice(choices), 'item') else rng.choice(choices)
    raise ValueError(f'Unknown type: {t}')


def sample_global(space: Dict[str, Dict[str, Any]], rng: np.random.Generator) -> Dict[str, Any]:
    return {k: sample_from_spec(v, rng) for k, v in space.items()}


def sample_local(space: Dict[str, Dict[str, Any]], incumbent: Dict[str, Any], rng: np.random.Generator, frac: float = 0.15):
    return {k: sample_from_spec(space[k], rng, center=incumbent[k], frac=frac) for k in space}


def build_choice_space(space: Dict[str, Dict[str, Any]], elite: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not elite:
        return space
    out = {}
    for k, spec in space.items():
        t = spec['type']
        vals = [e[k] for e in elite]
        if t in ('float', 'int'):
            arr = np.asarray(vals, dtype=float)
            lo = max(float(spec['low']), float(np.quantile(arr, 0.2)))
            hi = min(float(spec['high']), float(np.quantile(arr, 0.8)))
            if lo >= hi:
                lo, hi = float(spec['low']), float(spec['high'])
            out[k] = dict(spec)
            out[k]['low'] = int(np.floor(lo)) if t == 'int' else float(lo)
            out[k]['high'] = int(np.ceil(hi)) if t == 'int' else float(hi)
        else:
            counts = pd.Series(vals).value_counts()
            keep = list(counts.index[: max(1, math.ceil(len(counts) / 2))])
            out[k] = {'type': 'categorical', 'choices': keep}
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
) -> Tuple[float, float, List[float]]:
    scores = []
    for r in range(repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + r)
        for tr, va in cv.split(X, y):
            est = estimator_builder(config, base_seed + r)
            est.fit(X[tr], y[tr])
            pred = est.predict(X[va])
            if metric == 'balanced_accuracy':
                s = balanced_accuracy_score(y[va], pred)
            else:
                s = accuracy_score(y[va], pred)
            scores.append(float(s))
    return float(np.mean(scores)), float(np.std(scores)), scores


@dataclass
class SearchResult:
    best_config: Dict[str, Any]
    best_score: float
    history: pd.DataFrame


def run_random_search(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: Dict[str, Dict[str, Any]],
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
) -> SearchResult:
    rng = np.random.default_rng(seed)
    rows = []
    best_score = -np.inf
    best_config = None
    for t in range(n_iter):
        cfg = sample_global(space, rng)
        mean_score, std_score, _ = crossval_score(estimator_builder, cfg, X, y, inner_splits, inner_repeats, seed + 1000 + t, metric)
        rows.append({'iter': t + 1, 'action': 'G', 'score_mean': mean_score, 'score_std': std_score, 'config': json.dumps(cfg)})
        if mean_score > best_score:
            best_score = mean_score
            best_config = cfg
    return SearchResult(best_config=best_config, best_score=best_score, history=pd.DataFrame(rows))


def run_adaptive_rbeesec(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: Dict[str, Dict[str, Any]],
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
) -> SearchResult:
    if p0 is None:
        p0 = {'G': 0.45, 'L': 0.20, 'R': 0.15, 'C': 0.20}
    rng = np.random.default_rng(seed)
    archive = {}
    rewards = {a: deque([0.0], maxlen=reward_window) for a in ['G', 'L', 'R', 'C']}
    probs = p0.copy()
    rows = []
    incumbent_key = None

    for t in range(1, n_iter + 1):
        if len(archive) < burn_in or incumbent_key is None:
            action = 'G'
        else:
            p = np.array([probs[a] for a in ['G', 'L', 'R', 'C']], dtype=float)
            p = p / p.sum()
            action = rng.choice(['G', 'L', 'R', 'C'], p=p).item()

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
            cfg = sample_global(space, rng)

        prev_best = archive[incumbent_key]['mean'] if incumbent_key is not None else -np.inf
        mean_score, std_score, fold_scores = crossval_score(estimator_builder, cfg, X, y, inner_splits, inner_repeats, seed + 2000 + t, metric)
        key = config_to_key(cfg)
        if key in archive:
            archive[key]['scores'].extend(fold_scores)
            archive[key]['mean'] = float(np.mean(archive[key]['scores']))
            archive[key]['std'] = float(np.std(archive[key]['scores']))
        else:
            archive[key] = {'config': cfg, 'scores': list(fold_scores), 'mean': mean_score, 'std': std_score}

        incumbent_key = max(archive, key=lambda k: archive[k]['mean'])
        new_best = archive[incumbent_key]['mean']
        reward = max(0.0, new_best - (prev_best if np.isfinite(prev_best) else 0.0))
        rewards[action].append(reward)

        utility = np.array([np.mean(rewards[a]) for a in ['G', 'L', 'R', 'C']], dtype=float)
        utility = utility - utility.max()
        raw = np.exp(utility / max(temperature, 1e-6))
        raw = raw / raw.sum()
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


def run_optuna_tpe(
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: Dict[str, Dict[str, Any]],
    X,
    y,
    n_iter: int = 40,
    inner_splits: int = 3,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
) -> SearchResult:
    import optuna
    sampler = optuna.samplers.TPESampler(seed=seed)
    rows = []

    def objective(trial):
        cfg = {}
        for k, spec in space.items():
            if spec['type'] == 'float':
                cfg[k] = trial.suggest_float(k, spec['low'], spec['high'], log=spec.get('log', False))
            elif spec['type'] == 'int':
                cfg[k] = trial.suggest_int(k, spec['low'], spec['high'])
            elif spec['type'] == 'categorical':
                cfg[k] = trial.suggest_categorical(k, spec['choices'])
        mean_score, std_score, _ = crossval_score(estimator_builder, cfg, X, y, inner_splits, inner_repeats, seed + 3000 + trial.number, metric)
        rows.append({'iter': trial.number + 1, 'action': 'TPE', 'score_mean': mean_score, 'score_std': std_score, 'config': json.dumps(cfg)})
        return mean_score

    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_iter, show_progress_bar=False)
    return SearchResult(best_config=study.best_params, best_score=float(study.best_value), history=pd.DataFrame(rows))


def nested_cv_benchmark(
    X,
    y,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: Dict[str, Dict[str, Any]],
    methods: List[str],
    outer_splits: int = 5,
    inner_splits: int = 3,
    n_iter: int = 30,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    label: str = 'dataset',
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    all_rows = []
    histories = []
    for fold_id, (tr, te) in enumerate(outer.split(X, y), start=1):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for method in methods:
            if method == 'adaptive_rbeesec':
                res = run_adaptive_rbeesec(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + fold_id, metric=metric)
            elif method == 'random_search':
                res = run_random_search(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + fold_id, metric=metric)
            elif method == 'optuna_tpe':
                res = run_optuna_tpe(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + fold_id, metric=metric)
            else:
                continue
            est = estimator_builder(res.best_config, seed + 9000 + fold_id)
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            all_rows.append({
                'dataset': label,
                'fold': fold_id,
                'method': method,
                'inner_best_score': res.best_score,
                'test_accuracy': float(accuracy_score(yte, pred)),
                'test_balanced_accuracy': float(balanced_accuracy_score(yte, pred)),
                'best_config': json.dumps(res.best_config),
            })
            h = res.history.copy()
            h['dataset'] = label
            h['fold'] = fold_id
            h['method'] = method
            histories.append(h)
    results = pd.DataFrame(all_rows)
    hist = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    return results, hist


def repeated_holdout_benchmark(
    X,
    y,
    estimator_builder: Callable[[Dict[str, Any], int], Any],
    space: Dict[str, Dict[str, Any]],
    methods: List[str],
    n_repeats: int = 5,
    test_size: float = 0.2,
    inner_splits: int = 3,
    n_iter: int = 30,
    inner_repeats: int = 1,
    seed: int = 0,
    metric: str = 'accuracy',
    label: str = 'dataset',
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=n_repeats, test_size=test_size, random_state=seed)
    all_rows = []
    histories = []
    for rep, (tr, te) in enumerate(splitter.split(X, y), start=1):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for method in methods:
            if method == 'adaptive_rbeesec':
                res = run_adaptive_rbeesec(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + rep, metric=metric)
            elif method == 'random_search':
                res = run_random_search(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + rep, metric=metric)
            elif method == 'optuna_tpe':
                res = run_optuna_tpe(estimator_builder, space, Xtr, ytr, n_iter=n_iter, inner_splits=inner_splits, inner_repeats=inner_repeats, seed=seed + rep, metric=metric)
            else:
                continue
            est = estimator_builder(res.best_config, seed + 11000 + rep)
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            all_rows.append({
                'dataset': label,
                'repeat': rep,
                'method': method,
                'inner_best_score': res.best_score,
                'test_accuracy': float(accuracy_score(yte, pred)),
                'test_balanced_accuracy': float(balanced_accuracy_score(yte, pred)),
                'best_config': json.dumps(res.best_config),
            })
            h = res.history.copy()
            h['dataset'] = label
            h['repeat'] = rep
            h['method'] = method
            histories.append(h)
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
            probability=False,
            random_state=seed,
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


SVC_SPACE = {
    'C': {'type': 'float', 'low': 1e-3, 'high': 1e2, 'log': True},
    'gamma': {'type': 'float', 'low': 1e-4, 'high': 1e0, 'log': True},
    'kernel': {'type': 'categorical', 'choices': ['rbf', 'poly', 'sigmoid']},
}

MLP_SPACE = {
    'n_layers': {'type': 'int', 'low': 1, 'high': 3},
    'hidden_units': {'type': 'int', 'low': 32, 'high': 128},
    'learning_rate_init': {'type': 'float', 'low': 1e-4, 'high': 1e-1, 'log': True},
    'batch_size': {'type': 'int', 'low': 16, 'high': 128},
    'alpha': {'type': 'float', 'low': 1e-6, 'high': 1e-2, 'log': True},
    'activation': {'type': 'categorical', 'choices': ['relu', 'tanh']},
}
