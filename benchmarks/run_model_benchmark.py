"""Build the manuscript figures and LaTeX tables from the benchmark CSVs.

Reads the files written by ``run_experiment_example.py`` (default: ``<repo>/output``)

    svc_nested_results.csv / svc_nested_history.csv
    mlp_holdout_results.csv / mlp_holdout_history.csv
    adaptive_global_p0_ablation_results.csv        (optional)

and writes, by default under ``<repo>/output/manuscript``:

    figures/cd_svc.pdf  cd_mlp.pdf  cd_pooled.pdf  anytime_rank.pdf
            convergence.pdf  action_probabilities.pdf  ablation_p0.pdf
    tables/results_svc.tex  results_mlp.tex

Usage:
    uv run python benchmarks/make_manuscript_assets.py [--results-dir DIR] [--output-dir DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_results import plot_critical_difference_diagram

REPO_ROOT = Path(__file__).resolve().parents[1]
METRIC = 'test_balanced_accuracy'

# Column order used in the manuscript tables and figures.
METHOD_ORDER = ['adaptive_ashet', 'random_search', 'optuna_tpe', 'smac3', 'bohb']
METHOD_NAMES = {
    'adaptive_ashet': 'ASHET',
    'random_search': 'Random',
    'optuna_tpe': 'TPE',
    'smac3': 'SMAC3',
    'bohb': 'BOHB',
    'dehb': 'DEHB',
}
ACTIONS = ['G', 'L', 'R', 'C']

FAMILIES = {
    'svc': {
        'title': 'SVM',
        'results': 'svc_nested_results.csv',
        'history': 'svc_nested_history.csv',
        'caption': 'SVC: outer-test balanced accuracy (mean $\\pm$ s.d. over {n} outer folds of nested CV).',
        'label': 'tab:results-svc',
    },
    'mlp': {
        'title': 'MLP',
        'results': 'mlp_holdout_results.csv',
        'history': 'mlp_holdout_history.csv',
        'caption': 'MLP: outer-test balanced accuracy (mean $\\pm$ s.d. over {n} repeated stratified holdouts).',
        'label': 'tab:results-mlp',
    },
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-dir', type=Path, default=REPO_ROOT / 'output',
                   help='Directory with the benchmark CSVs (default: <repo>/output).')
    p.add_argument('--output-dir', type=Path, default=None,
                   help='Where figures/ and tables/ are written (default: <results-dir>/manuscript).')
    p.add_argument('--alpha', type=float, default=0.05, help='Nemenyi significance level.')
    p.add_argument('--convergence-datasets', nargs='+', default=None,
                   help='Datasets for the convergence figure (default: first six alphabetically).')
    return p.parse_args()


# ----------------------------------------------------------------------------- loading

def _read(results_dir: Path, name: str) -> pd.DataFrame | None:
    path = results_dir / name
    if not path.exists():
        print(f'[skip] missing {path}')
        return None
    return pd.read_csv(path)


def _methods_present(frame: pd.DataFrame) -> list[str]:
    present = set(frame['method'])
    ordered = [m for m in METHOD_ORDER if m in present]
    return ordered + sorted(present - set(ordered))


def _split_col(frame: pd.DataFrame) -> str:
    return 'fold' if 'fold' in frame.columns else 'repeat'


def _dataset_means(results: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """dataset x method matrix of outer-split means (complete rows only)."""
    return results.groupby(['dataset', 'method'])[metric].mean().unstack('method').dropna()


# ----------------------------------------------------------------------------- tables

def write_results_table(results: pd.DataFrame, family: dict, path: Path) -> None:
    methods = _methods_present(results)
    grouped = results.groupby(['dataset', 'method'])[METRIC]
    mean = grouped.mean().unstack('method')[methods]
    std = grouped.std(ddof=1).unstack('method')[methods].fillna(0.0)
    n_splits = int(results.groupby(['dataset', 'method']).size().max())

    rounded = mean.round(3)
    best = rounded.eq(rounded.max(axis=1), axis=0)  # ties on the printed value are all bold
    ranks = mean.rank(axis=1, ascending=False, method='average')

    lines = [
        r'\begin{table}[t]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}',
        r'\caption{' + family['caption'].format(n=n_splits) + r' Best mean per dataset in bold. '
        r'Average rank over the ' + str(len(mean)) + r' datasets (1 = best).}',
        r'\label{' + family['label'] + '}',
        r'\begin{tabular}{l' + 'c' * len(methods) + '}', r'\toprule',
        'Dataset & ' + ' & '.join(METHOD_NAMES.get(m, m) for m in methods) + r' \\', r'\midrule',
    ]
    for ds in mean.index:
        cells = []
        for m in methods:
            val = f'{mean.loc[ds, m]:.3f}'
            cells.append((r'\textbf{' + val + '}' if best.loc[ds, m] else val) + f' $\\pm$ {std.loc[ds, m]:.3f}')
        lines.append(ds.replace('&', r'\&') + ' & ' + ' & '.join(cells) + r' \\')
    lines += [
        r'\midrule',
        'Mean & ' + ' & '.join(f'{mean[m].mean():.3f}' for m in methods) + r' \\',
        'Average rank & ' + ' & '.join(f'{ranks[m].mean():.2f}' for m in methods) + r' \\',
        'Wins & ' + ' & '.join(str(int(best[m].sum())) for m in methods) + r' \\',
        r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
    ]
    path.write_text('\n'.join(lines))
    print(f'wrote {path}')


# ----------------------------------------------------------------------------- figures

def fig_critical_difference(frames: dict[str, pd.DataFrame], alpha: float, fig_dir: Path) -> None:
    pooled = []
    for key, res in frames.items():
        res = res.copy()
        res['method'] = res['method'].map(lambda m: METHOD_NAMES.get(m, m))
        plot_critical_difference_diagram(res, METRIC, alpha, fig_dir / f'cd_{key}.pdf')
        res['dataset'] = key + ':' + res['dataset']
        pooled.append(res)
    if len(pooled) > 1:
        plot_critical_difference_diagram(pd.concat(pooled, ignore_index=True), METRIC, alpha, fig_dir / 'cd_pooled.pdf')


def _history_curves(history: pd.DataFrame) -> pd.DataFrame:
    """Mean best_so_far per (dataset, method, evaluation index), averaged over outer splits."""
    split = _split_col(history)
    h = history.sort_values(['dataset', 'method', split, 'iter']).copy()
    h['step'] = h.groupby(['dataset', 'method', split]).cumcount() + 1
    return h.groupby(['dataset', 'method', 'step'])['best_so_far'].mean().reset_index()


def fig_anytime_rank(histories: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(histories), figsize=(5.2 * len(histories), 3.6), sharey=True, squeeze=False)
    for ax, (key, hist) in zip(axes[0], histories.items()):
        curves = _history_curves(hist)
        wide = curves.pivot_table(index=['dataset', 'step'], columns='method', values='best_so_far').dropna()
        ranks = wide.rank(axis=1, ascending=False).groupby('step').mean()
        for m in [m for m in METHOD_ORDER if m in ranks.columns] + [m for m in ranks.columns if m not in METHOD_ORDER]:
            ax.plot(ranks.index, ranks[m], label=METHOD_NAMES.get(m, m))
        ax.set_title(FAMILIES[key]['title'])
        ax.set_xlabel('Evaluations')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Average rank (lower is better)')
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'anytime_rank.pdf')
    plt.close(fig)


def fig_convergence(histories: dict[str, pd.DataFrame], datasets: list[str] | None, fig_dir: Path) -> None:
    common = sorted(set.intersection(*(set(h['dataset']) for h in histories.values())))
    chosen = (datasets or common)[:6]
    fig, axes = plt.subplots(len(histories), len(chosen), figsize=(2.6 * len(chosen), 2.4 * len(histories)),
                             squeeze=False, sharex='row')
    for r, (key, hist) in enumerate(histories.items()):
        curves = _history_curves(hist)
        for c, ds in enumerate(chosen):
            ax = axes[r][c]
            sub = curves[curves['dataset'] == ds]
            for m in _methods_present(hist):
                s = sub[sub['method'] == m]
                ax.plot(s['step'], s['best_so_far'], label=METHOD_NAMES.get(m, m), linewidth=1.2)
            if r == 0:
                ax.set_title(ds, fontsize=8)
            if r == len(histories) - 1:
                ax.set_xlabel('Evaluations', fontsize=8)
            if c == 0:
                ax.set_ylabel(f'{FAMILIES[key]["title"]}\nincumbent inner bal. acc.', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / 'convergence.pdf')
    plt.close(fig)


def fig_action_probabilities(histories: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    cols = [f'p{a}' for a in ACTIONS]
    fig, axes = plt.subplots(1, len(histories), figsize=(5.2 * len(histories), 3.4), sharey=True, squeeze=False)
    for ax, (key, hist) in zip(axes[0], histories.items()):
        h = hist[hist['method'] == 'adaptive_ashet']
        if h.empty or not set(cols) <= set(h.columns):
            ax.set_title(f'{FAMILIES[key]["title"]} (no adaptive_ashet history)')
            continue
        mean = h.groupby('iter')[cols].mean()
        for a, col in zip(ACTIONS, cols):
            ax.plot(mean.index, mean[col], label=a)
        ax.axhline(0.25, color='grey', linestyle=':', linewidth=0.8)
        ax.set_title(FAMILIES[key]['title'])
        ax.set_xlabel('Iteration $t$')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Mean $p_t(a)$')
    axes[0][-1].legend(frameon=False, title='Action')
    fig.tight_layout()
    fig.savefig(fig_dir / 'action_probabilities.pdf')
    plt.close(fig)


def fig_ablation_p0(ablation: pd.DataFrame, fig_dir: Path) -> None:
    mean = ablation.groupby(['dataset', 'ablation_global_p0'])[METRIC].mean().unstack('ablation_global_p0').dropna()
    p0 = list(mean.columns)
    dev = mean.sub(mean.mean(axis=1), axis=0)
    ranks = mean.rank(axis=1, ascending=False).mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for ds in dev.index:
        a1.plot(p0, dev.loc[ds], color='grey', alpha=0.5, linewidth=0.8)
    a1.plot(p0, dev.mean(), color='C0', linewidth=2, marker='o', label='Mean over datasets')
    a1.axhline(0, color='black', linewidth=0.5)
    a1.set_xlabel('Initial global probability $p_0(G)$')
    a1.set_ylabel('Deviation from dataset mean')
    a1.legend(frameon=False, fontsize=8)
    a2.plot(p0, ranks.values, marker='o', color='C0')
    a2.set_xlabel('Initial global probability $p_0(G)$')
    a2.set_ylabel('Average Friedman rank')
    stat, pval = stats.friedmanchisquare(*[mean[c].to_numpy() for c in p0]) if len(p0) > 2 and len(mean) > 1 else (np.nan, np.nan)
    a2.set_title(f'Friedman $p={pval:.2f}$', fontsize=9)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / 'ablation_p0.pdf')
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main() -> None:
    args = _parse_args()
    out = args.output_dir or (args.results_dir / 'manuscript')
    fig_dir, tab_dir = out / 'figures', out / 'tables'
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    results, histories = {}, {}
    for key, fam in FAMILIES.items():
        res = _read(args.results_dir, fam['results'])
        hist = _read(args.results_dir, fam['history'])
        if res is not None:
            results[key] = res
            write_results_table(res, fam, tab_dir / f'results_{key}.tex')
        if hist is not None:
            histories[key] = hist

    if results:
        fig_critical_difference(results, args.alpha, fig_dir)
    if histories:
        fig_anytime_rank(histories, fig_dir)
        fig_convergence(histories, args.convergence_datasets, fig_dir)
        fig_action_probabilities(histories, fig_dir)
    ablation = _read(args.results_dir, 'adaptive_global_p0_ablation_results.csv')
    if ablation is not None:
        fig_ablation_p0(ablation, fig_dir)
    print(f'Manuscript assets written to {out.resolve()}')


if __name__ == '__main__':
    main()
