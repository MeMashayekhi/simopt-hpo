"""Held-out benchmark on curated OpenML suites (the manuscript's main comparison).

Datasets (loaded with scikit-learn's ``fetch_openml``, cached in ``<output-dir>/openml_cache``):

    classification  12 datasets from OpenML-CC18 (study 99)
    regression       8 datasets from OpenML-CTR23 (study 353)
    multilabel       yeast, scene, emotions

Selection rule (fixed before any held-out run; see DATASETS below): from each suite keep the
datasets with at most 100 features and at most 50,000 instances, drop the 12 datasets of the
earlier study, sort by instance count and take 12 (CC18) or 8 (CTR23) at evenly spaced positions.
None of these datasets was used to design any ASHET variant: that was done on the
development suite of ``run_task_benchmark.py``.

Protocol (as in the manuscript): datasets above 5,000 instances are subsampled to 5,000 (seed 0,
stratified for classification). SVM: nested cross-validation, 5 outer folds, T=60. MLP: 5 repeated
80/20 holdouts, T=50. Inner evaluation: 2 repeats of 3-fold CV. Every (dataset, model) pair is one
job in which all methods share the outer splits, so comparisons are paired.

Outputs (default ``<repo>/output/suite``): results.csv, history.csv, p0_results.csv (with
--p0-sweep), summary.txt.

Examples:
    uv run --extra benchmarks python benchmarks/run_suite_benchmark.py
    uv run --extra benchmarks python benchmarks/run_suite_benchmark.py --models svm --datasets car churn
    uv run --extra benchmarks python benchmarks/run_suite_benchmark.py --summary-only
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import copy
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from simopt_hpo import TASK_METRIC, make_builder, search_space_for
from simopt_hpo.optimizers import nested_cv_benchmark, repeated_holdout_benchmark

from run_task_benchmark import summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_INSTANCES = 5000

DEFAULT_METHODS = ['ashet_race', 'adaptive_ashet', 'ashet_logfloor', 'ashet_tpe_crn',
                   'random_search', 'optuna_tpe', 'smac3', 'bohb']

# name -> (task type, OpenML data id)
DATASETS = {
    # OpenML-CC18
    'dresses-sales': ('classification', 23381),
    'ilpd': ('classification', 1480),
    'pima-diabetes': ('classification', 37),
    'tic-tac-toe': ('classification', 50),
    'MiceProtein': ('classification', 40966),
    'car': ('classification', 40975),
    'mfeat-zernike': ('classification', 22),
    'splice': ('classification', 46),
    'churn': ('classification', 40701),
    'first-order-theorem': ('classification', 1475),
    'pendigits': ('classification', 32),
    'adult': ('classification', 1590),
    # OpenML-CTR23
    'forest_fires': ('regression', 44962),
    'QSAR_fish_toxicity': ('regression', 44970),
    'airfoil_self_noise': ('regression', 44957),
    'abalone': ('regression', 44956),
    'pumadyn32nh': ('regression', 44981),
    'miami_housing': ('regression', 44983),
    'health_insurance': ('regression', 44993),
    'sarcos': ('regression', 44976),
    # Multilabel
    'yeast': ('multilabel_classification', 40597),
    'scene': ('multilabel_classification', 40595),
    'emotions': ('multilabel_classification', 40589),
}

PROTOCOL = {
    'svm': {'n_iter': 60, 'seed': 42},
    'mlp': {'n_iter': 50, 'seed': 123},
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--methods', nargs='+', default=DEFAULT_METHODS)
    p.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    p.add_argument('--models', nargs='+', default=['svm', 'mlp'], choices=list(PROTOCOL))
    p.add_argument('--outer', type=int, default=5, help='Outer folds (SVM) or holdout repeats (MLP).')
    p.add_argument('--inner-splits', type=int, default=3)
    p.add_argument('--inner-repeats', type=int, default=2)
    p.add_argument('--n-iter-scale', type=float, default=1.0,
                   help='Multiply the evaluation budgets (60 SVM, 50 MLP), e.g. 0.2 for a quick check.')
    p.add_argument('--p0-sweep', action='store_true',
                   help='Also run original ASHET on SVM/classification with p0(G) in {0.2,...,0.8}.')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--reference', default='ashet_race')
    p.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'output' / 'suite')
    p.add_argument('--summary-only', action='store_true')
    return p.parse_args()


def _to_matrix(X: pd.DataFrame) -> np.ndarray:
    numeric = X.select_dtypes(include=['number', 'bool']).astype(float)
    other = X.select_dtypes(exclude=['number', 'bool'])
    if not other.empty:
        numeric = pd.concat([numeric, pd.get_dummies(other.astype('category'), dummy_na=True).astype(float)], axis=1)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    return numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=float)


def _to_binary(col: pd.Series) -> np.ndarray:
    s = col.astype(str).str.strip().str.lower()
    return s.isin(['1', '1.0', 'true', 't', 'yes']).to_numpy(dtype=int)


def load_dataset(name: str, cache: Path) -> tuple[str, np.ndarray, np.ndarray]:
    task, data_id = DATASETS[name]
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser='auto', data_home=str(cache))
    X = _to_matrix(bunch.data)
    target = bunch.target
    if task == 'multilabel_classification':
        y = np.column_stack([_to_binary(target[c]) for c in target.columns])
    elif task == 'regression':
        y = pd.to_numeric(target, errors='coerce').to_numpy(dtype=float)
        keep = np.isfinite(y)
        X, y = X[keep], y[keep]
    else:
        y = LabelEncoder().fit_transform(target.astype(str))
    if len(y) > MAX_INSTANCES:
        X, _, y, _ = train_test_split(X, y, train_size=MAX_INSTANCES, random_state=0,
                                      stratify=y if task == 'classification' else None)
    return task, X, y


def _job(name: str, model: str, methods: list[str], args: argparse.Namespace,
         p0: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    logging.getLogger('simopt_hpo').setLevel(logging.WARNING)
    task, X, y = load_dataset(name, args.output_dir / 'openml_cache')
    proto = PROTOCOL[model]
    n_iter = max(6, int(round(proto['n_iter'] * args.n_iter_scale)))
    seed = proto['seed']
    label = f'{name}__{model}'
    if p0 is not None:
        seed = seed + 1000 * list(DATASETS).index(name) + int(round(p0 * 100))
        label += f'__p0_{p0:.2f}'
    common = dict(
        estimator_builder=make_builder(model, task), space=copy.deepcopy(search_space_for(model, task)),
        methods=methods, inner_splits=args.inner_splits, n_iter=n_iter, inner_repeats=args.inner_repeats,
        seed=seed, metric=TASK_METRIC[task], label=label, output_dir=args.output_dir,
        adaptive_p0_global=p0,
    )
    if model == 'svm':
        res, hist = nested_cv_benchmark(X, y, outer_splits=args.outer, **common)
    else:
        res, hist = repeated_holdout_benchmark(X, y, n_repeats=args.outer, test_size=0.2, **common)
        res = res.rename(columns={'repeat': 'fold'})
        hist = hist.rename(columns={'repeat': 'fold'})
    for frame in (res, hist):
        frame['dataset'] = name
        frame['task'] = task
        frame['model'] = model
        frame['seed'] = seed
        if p0 is not None:
            frame['p0'] = p0
    return res, hist


def _run(jobs, args) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    parts = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(_job, job[0], job[1], job[2], args, *job[3:]): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), start=1):
            job = futures[fut]
            try:
                parts.append(fut.result())
                print(f'[{i}/{len(jobs)}] finished {job[0]} {job[1]}' + (f' p0={job[3]}' if len(job) > 3 else ''), flush=True)
            except Exception as exc:  # keep the other jobs going; report at the end
                print(f'[{i}/{len(jobs)}] FAILED {job[0]} {job[1]}: {exc!r}', flush=True)
    return parts


def main() -> None:
    args = _parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if not args.summary_only:
        # Download every dataset once, in this process, before the workers start.
        for name in args.datasets:
            task, X, y = load_dataset(name, out / 'openml_cache')
            print(f'loaded {name}: task={task} n={len(y)} d={X.shape[1]}', flush=True)

        jobs = [(name, model, args.methods) for model in args.models for name in args.datasets]
        parts = _run(jobs, args)
        if parts:
            pd.concat([p[0] for p in parts], ignore_index=True).to_csv(out / 'results.csv', index=False)
            pd.concat([p[1] for p in parts], ignore_index=True).to_csv(out / 'history.csv', index=False)

        if args.p0_sweep and 'svm' in args.models:
            clf = [n for n in args.datasets if DATASETS[n][0] == 'classification']
            p0_jobs = [(n, 'svm', ['adaptive_ashet'], p0) for p0 in (0.2, 0.35, 0.5, 0.65, 0.8) for n in clf]
            p0_parts = _run(p0_jobs, args)
            if p0_parts:
                pd.concat([p[0] for p in p0_parts], ignore_index=True).to_csv(out / 'p0_results.csv', index=False)

    results = pd.read_csv(out / 'results.csv')
    history = pd.read_csv(out / 'history.csv')
    blocks = []
    for model in sorted(results['model'].unique()):
        r, h = results[results['model'] == model], history[history['model'] == model]
        blocks.append(f'==================== {model.upper()} ====================\n' + summarize(r, h, args.reference))
    # Each model has its own protocol seed; in the pooled block a "dataset" is a
    # (model, dataset) pair, so collapse the seed to one value to keep the label honest.
    pooled_r = results.assign(dataset=results['model'] + ':' + results['dataset'], seed=0)
    pooled_h = history.assign(dataset=history['model'] + ':' + history['dataset'], seed=0)
    blocks.append('==================== POOLED (dataset x model) ====================\n'
                  + summarize(pooled_r, pooled_h, args.reference))
    text = '\n'.join(blocks)
    (out / 'summary.txt').write_text(text)
    print(text)
    print(f'Written to {out.resolve()}')


if __name__ == '__main__':
    main()
