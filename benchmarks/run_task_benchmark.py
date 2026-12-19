"""Compare SimOpt-HPO and baselines on nine offline scikit-learn tasks (the development suite).

Three tasks of each type, all built into scikit-learn (nothing is downloaded):

    classification   breast_cancer, digits, noisy_synth (15% flipped labels)
    regression       diabetes, friedman1, friedman2
    multilabel       ml_synth_a, ml_synth_b, ml_synth_c

Every (dataset, seed) pair is one nested-CV job; jobs run in parallel processes.
All methods share the outer splits of a job, so the comparison is paired.

Outputs (default ``<repo>/output/task_benchmark``):

    results.csv   one row per dataset x seed x outer fold x method (outer-test score)
    history.csv   one row per inner evaluation
    summary.txt   mean scores, average ranks (overall and per task type), and
                  Holm-corrected Wilcoxon tests of --reference against every other method

SimOpt-HPO was designed on this suite against development-stage variants that are
available in simopt-hpo v0.1.0 (run this script from that release to reproduce them).

Examples:
    uv run python benchmarks/run_task_benchmark.py
    uv run python benchmarks/run_task_benchmark.py --seeds 7 8 9 --n-iter 60
    uv run python benchmarks/run_task_benchmark.py --model mlp --datasets diabetes friedman1
    uv run python benchmarks/run_task_benchmark.py --summary-only
"""
import os

# One BLAS thread per process: parallelism comes from the job pool.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import datasets as skd

from simopt_hpo import TASK_METRIC, make_builder, search_space_for
from simopt_hpo.optimizers import nested_cv_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_METHODS = ['simopt_hpo', 'random_search', 'optuna_tpe']

# name -> (task type, loader returning X, y). Edit or extend this table to change the suite.
DATASETS = {
    'breast_cancer': ('classification', lambda: skd.load_breast_cancer(return_X_y=True)),
    'digits': ('classification', lambda: skd.load_digits(return_X_y=True)),
    'noisy_synth': ('classification', lambda: skd.make_classification(
        n_samples=800, n_features=20, n_informative=6, n_redundant=4,
        flip_y=0.15, class_sep=0.8, random_state=0)),
    'diabetes': ('regression', lambda: skd.load_diabetes(return_X_y=True)),
    'friedman1': ('regression', lambda: skd.make_friedman1(n_samples=600, noise=1.0, random_state=0)),
    'friedman2': ('regression', lambda: skd.make_friedman2(n_samples=600, noise=50.0, random_state=0)),
    'ml_synth_a': ('multilabel_classification', lambda: skd.make_multilabel_classification(
        n_samples=600, n_features=15, n_classes=4, random_state=0)),
    'ml_synth_b': ('multilabel_classification', lambda: skd.make_multilabel_classification(
        n_samples=600, n_features=20, n_classes=5, n_labels=3, random_state=1)),
    'ml_synth_c': ('multilabel_classification', lambda: skd.make_multilabel_classification(
        n_samples=600, n_features=10, n_classes=3, allow_unlabeled=False, random_state=2)),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--methods', nargs='+', default=DEFAULT_METHODS)
    p.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    p.add_argument('--model', default='svm', choices=['svm', 'mlp', 'gbm'])
    p.add_argument('--n-iter', type=int, default=40, help='Inner evaluations per outer fold (default: 40).')
    p.add_argument('--outer-splits', type=int, default=5)
    p.add_argument('--inner-splits', type=int, default=3)
    p.add_argument('--inner-repeats', type=int, default=1)
    p.add_argument('--seeds', type=int, nargs='+', default=[7],
                   help='One full replicate (new outer splits and search seeds) per seed.')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--reference', default='simopt_hpo',
                   help='Method tested against every other method in the summary.')
    p.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'output' / 'task_benchmark')
    p.add_argument('--summary-only', action='store_true',
                   help='Do not run anything; rebuild summary.txt from results.csv and history.csv.')
    return p.parse_args()


def _job(name: str, seed: int, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    task, loader = DATASETS[name]
    X, y = loader()
    space = copy.deepcopy(search_space_for(args.model, task))
    res, hist = nested_cv_benchmark(
        np.asarray(X, dtype=float), np.asarray(y), make_builder(args.model, task), space,
        methods=args.methods, outer_splits=args.outer_splits, inner_splits=args.inner_splits,
        n_iter=args.n_iter, inner_repeats=args.inner_repeats, seed=seed,
        metric=TASK_METRIC[task], label=f'{name}__seed{seed}',
        output_dir=args.output_dir,  # per-job checkpoints: an interrupted run resumes
    )
    for frame in (res, hist):
        frame['dataset'] = name
        frame['task'] = task
        frame['seed'] = seed
        frame['model'] = args.model
    return res, hist


def _holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return list(adjusted)


def summarize(results: pd.DataFrame, history: pd.DataFrame, reference: str) -> str:
    lines = []
    mean = results.groupby(['dataset', 'method'])['test_score'].mean().unstack('method')
    task_of = results.groupby('dataset')['task'].first()
    ranks = mean.rank(axis=1, ascending=False)
    n_seeds = results['seed'].nunique()

    lines.append(f'Outer-test score, mean over folds and {n_seeds} seed(s)')
    lines.append(mean.round(4).to_string())
    lines.append('\nAverage rank (1 = best)')
    lines.append(ranks.mean().sort_values().round(2).to_string())
    lines.append('\nAverage rank by task type')
    lines.append(ranks.groupby(task_of).mean().round(2).to_string())

    if mean.shape[1] > 2 and mean.shape[0] > 1:
        chi2, p = stats.friedmanchisquare(*[mean[c] for c in mean.columns])
        lines.append(f'\nFriedman: chi2={chi2:.2f}, p={p:.4f}, N={len(mean)} datasets, k={mean.shape[1]} methods')

    if reference in mean.columns:
        others = [m for m in mean.columns if m != reference]
        rows = []
        for m in others:
            d = mean[reference] - mean[m]
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            rows.append({'vs': m, 'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()),
                         'mean_diff': d.mean(), 'median_diff': d.median(), 'p': p})
        table = pd.DataFrame(rows)
        table['p_holm'] = _holm(table['p'].tolist())
        lines.append(f'\n{reference} vs others (Wilcoxon signed-rank over datasets, Holm-corrected)')
        lines.append(table.round(4).to_string(index=False))

    split = 'fold' if 'fold' in history.columns else 'repeat'
    best_raw = (history.groupby(['dataset', 'seed', split, 'method'])['score_mean'].max()
                .groupby(['dataset', 'method']).mean().unstack('method'))
    lines.append('\nSearch quality: average rank of the best single inner evaluation found')
    lines.append(best_raw.rank(axis=1, ascending=False).mean().sort_values().round(2).to_string())

    optimism = (results['inner_best_score'] - results['test_score']).groupby(results['method']).mean()
    lines.append('\nOptimism gap (reported inner score minus outer-test score)')
    lines.append(optimism.round(4).to_string())

    race = history[history['method'] == 'simopt_hpo']
    if not race.empty:
        shares = race.groupby(['method', 'action']).size().unstack('action', fill_value=0)
        lines.append('\nSimOpt-HPO action shares (T = TPE proposal, G = uniform draw, R = race replication)')
        lines.append(shares.div(shares.sum(axis=1), axis=0).round(3).to_string())
        distinct = race.groupby(['method', 'dataset', 'seed', split])['config'].nunique().groupby('method').mean()
        lines.append('\nDistinct configurations evaluated per tuning run')
        lines.append(distinct.round(1).to_string())
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = _parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    res_path, hist_path = out / 'results.csv', out / 'history.csv'

    if not args.summary_only:
        jobs = [(name, seed) for seed in args.seeds for name in args.datasets]
        parts = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = {pool.submit(_job, name, seed, args): (name, seed) for name, seed in jobs}
            for i, fut in enumerate(as_completed(futures), start=1):
                name, seed = futures[fut]
                parts.append(fut.result())
                print(f'[{i}/{len(jobs)}] finished {name} seed={seed}', flush=True)
        pd.concat([p[0] for p in parts], ignore_index=True).to_csv(res_path, index=False)
        pd.concat([p[1] for p in parts], ignore_index=True).to_csv(hist_path, index=False)

    summary = summarize(pd.read_csv(res_path), pd.read_csv(hist_path), args.reference)
    (out / 'summary.txt').write_text(summary)
    print(summary)
    print(f'Written to {out.resolve()}')


if __name__ == '__main__':
    main()
