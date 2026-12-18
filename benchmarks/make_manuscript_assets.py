"""Build the manuscript's figures, tables and statistics from the benchmark outputs.

Inputs (defaults):
    output/suite/results.csv, history.csv, p0_results.csv   (run_suite_benchmark.py; held-out suite)
    output/task_benchmark/results.csv, history.csv           (run_task_benchmark.py; development suite)

Outputs (default ``output/suite/manuscript``):
    figures/  cd_svm.pdf cd_mlp.pdf cd_pooled.pdf anytime_rank.pdf convergence.pdf
              action_probabilities.pdf ablation_p0.pdf race_diagnostics.pdf
    tables/   results_svm.tex results_mlp.tex variants.tex dev_suite.tex
    stats.json   every number quoted in the Results section

Usage:
    uv run --extra benchmarks python benchmarks/make_manuscript_assets.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_results import plot_critical_difference_diagram

REPO_ROOT = Path(__file__).resolve().parents[1]

NAMES = {
    'ashet_race': 'ASHET-R',
    'adaptive_ashet': 'ASHET-M',
    'ashet_logfloor': 'ASHET-M (log)',
    'ashet_tpe_crn': 'ASHET-TC',
    'ashet_tpe': 'ASHET-T',
    'ashet_crn': 'ASHET-C',
    'random_search': 'Random',
    'optuna_tpe': 'TPE',
    'smac3': 'SMAC3',
    'bohb': 'BOHB',
}
MAIN = ['ashet_race', 'adaptive_ashet', 'random_search', 'optuna_tpe', 'smac3', 'bohb']
VARIANTS = ['ashet_race', 'adaptive_ashet', 'ashet_logfloor', 'ashet_tpe_crn']
TASK_LABEL = {'classification': 'Classification (balanced accuracy)',
              'regression': 'Regression ($R^2$, clipped at 0)',
              'multilabel_classification': 'Multilabel (mean per-label balanced accuracy)'}
TASK_ORDER = list(TASK_LABEL)
MODEL_TITLE = {'svm': 'SVM', 'mlp': 'MLP'}
CONVERGENCE_DATASETS = ['car', 'churn', 'abalone', 'airfoil_self_noise', 'yeast', 'emotions']
COLORS = {m: f'C{i}' for i, m in enumerate(MAIN + ['ashet_logfloor', 'ashet_tpe_crn'])}


def _args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--suite-dir', type=Path, default=REPO_ROOT / 'output' / 'suite')
    p.add_argument('--dev-dir', type=Path, default=REPO_ROOT / 'output' / 'task_benchmark')
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--alpha', type=float, default=0.05)
    return p.parse_args()


# ----------------------------------------------------------------------------- statistics

def matrix(results: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    m = results[results['method'].isin(methods)].groupby(['dataset', 'method'])['test_score'].mean().unstack()
    return m[[x for x in methods if x in m.columns]].dropna()


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def test_block(mat: pd.DataFrame, reference: str, alpha: float) -> dict:
    k, n = mat.shape[1], mat.shape[0]
    ranks = mat.rank(axis=1, ascending=False)
    chi2, p = stats.friedmanchisquare(*[mat[c] for c in mat.columns])
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) - chi2 > 0 else float('inf')
    p_ff = float(stats.f.sf(ff, k - 1, (k - 1) * (n - 1)))
    cd = float(stats.studentized_range.isf(alpha, k, np.inf) / np.sqrt(2.0) * np.sqrt(k * (k + 1) / (6.0 * n)))
    comps = []
    for m in mat.columns:
        if m == reference:
            continue
        d = mat[reference] - mat[m]
        pw = float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
        comps.append({'vs': m, 'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()), 'ties': int((d == 0).sum()),
                      'mean_diff': float(d.mean()), 'median_diff': float(d.median()), 'p': pw})
    for c, a in zip(comps, holm([c['p'] for c in comps])):
        c['p_holm'] = a
    return {'n': n, 'k': k, 'avg_rank': ranks.mean().round(3).to_dict(),
            'friedman_chi2': float(chi2), 'friedman_p': float(p), 'iman_davenport_F': float(ff),
            'iman_davenport_p': p_ff, 'cd': cd, 'wilcoxon_vs_reference': comps}


# ----------------------------------------------------------------------------- tables

def results_table(results: pd.DataFrame, model: str, path: Path) -> None:
    r = results[results['model'] == model]
    methods = [m for m in MAIN if m in set(r['method'])]
    g = r[r['method'].isin(methods)].groupby(['dataset', 'method'])['test_score']
    mean, sd = g.mean().unstack()[methods], g.std(ddof=1).unstack()[methods].fillna(0.0)
    task_of = r.groupby('dataset')['task'].first()
    rounded = mean.round(3)
    best = rounded.eq(rounded.max(axis=1), axis=0)
    ranks = mean.rank(axis=1, ascending=False)
    n_out = int(r.groupby(['dataset', 'method']).size().max())
    proto = (f'mean $\\pm$ s.d. over {n_out} outer folds of nested CV' if model == 'svm'
             else f'mean $\\pm$ s.d. over {n_out} repeated 80/20 holdouts')
    lines = [r'\begin{table}[p]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{2.5pt}',
             r'\caption{' + MODEL_TITLE[model] + ': outer-test score on the held-out suite (' + proto
             + r'). Best mean per dataset in bold. Average rank over all ' + str(len(mean))
             + r' datasets (1 = best).}',
             r'\label{tab:results-' + model + '}',
             r'\begin{tabular}{l' + 'c' * len(methods) + '}', r'\toprule',
             'Dataset & ' + ' & '.join(NAMES[m] for m in methods) + r' \\']
    for task in TASK_ORDER:
        ds = sorted([d for d in mean.index if task_of[d] == task])
        if not ds:
            continue
        lines += [r'\midrule', r'\multicolumn{' + str(len(methods) + 1) + r'}{l}{\emph{' + TASK_LABEL[task] + r'}} \\']
        for d in ds:
            cells = []
            for m in methods:
                v = f'{mean.loc[d, m]:.3f}'
                cells.append((r'\textbf{' + v + '}' if best.loc[d, m] else v) + f'{{\\tiny$\\pm${sd.loc[d, m]:.3f}}}')
            lines.append(d.replace('_', r'\_') + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\midrule',
              'Average rank & ' + ' & '.join(f'{ranks[m].mean():.2f}' for m in methods) + r' \\',
              'Wins & ' + ' & '.join(str(int(best[m].sum())) for m in methods) + r' \\',
              r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    path.write_text('\n'.join(lines))


def variants_table(results: pd.DataFrame, path: Path, alpha: float) -> dict:
    out, rows = {}, []
    for model in ['svm', 'mlp', 'pooled']:
        r = results if model == 'pooled' else results[results['model'] == model]
        if model == 'pooled':
            r = r.assign(dataset=r['model'] + ':' + r['dataset'])
        mat = matrix(r, VARIANTS)
        if mat.shape[1] < 3:
            continue
        block = test_block(mat, 'ashet_race', alpha)
        out[model] = block
        label = {'svm': 'SVM', 'mlp': 'MLP', 'pooled': 'Pooled'}[model]
        rows.append(f'{label} ($N={block["n"]}$) & ' + ' & '.join(f'{block["avg_rank"][m]:.2f}' for m in mat.columns)
                    + f' & {block["friedman_p"]:.3f}' + r' \\')
        cols = list(mat.columns)
    lines = [r'\begin{table}[t]', r'\centering', r'\small',
             r'\caption{ASHET variants on the held-out suite: average rank among the four variants (1 = best) and Friedman $p$-value.}',
             r'\label{tab:variants}', r'\begin{tabular}{l' + 'c' * (len(cols) + 1) + '}', r'\toprule',
             ' & ' + ' & '.join(NAMES[m] for m in cols) + r' & Friedman $p$ \\', r'\midrule', *rows,
             r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    path.write_text('\n'.join(lines))
    return out


def dev_table(dev_dir: Path, path: Path) -> dict:
    res_path = dev_dir / 'results.csv'
    if not res_path.exists():
        return {}
    r = pd.read_csv(res_path)
    methods = [m for m in ['ashet_race', 'adaptive_ashet', 'ashet_tpe_crn', 'ashet_tpe', 'ashet_crn',
                           'random_search', 'optuna_tpe'] if m in set(r['method'])]
    mat = matrix(r, methods)
    ranks = mat.rank(axis=1, ascending=False)
    task_of = r.groupby('dataset')['task'].first()
    by_task = ranks.groupby(task_of).mean()
    lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3pt}',
             r'\caption{Development suite (nine scikit-learn tasks, SVM, $T=40$, three seeds), on which the ASHET variants were designed. Average rank (1 = best). These results are not confirmatory.}',
             r'\label{tab:dev}', r'\begin{tabular}{l' + 'c' * len(methods) + '}', r'\toprule',
             ' & ' + ' & '.join(NAMES[m] for m in methods) + r' \\', r'\midrule']
    for t in TASK_ORDER:
        if t in by_task.index:
            lines.append(TASK_LABEL[t].split(' (')[0] + ' & ' + ' & '.join(f'{by_task.loc[t, m]:.2f}' for m in methods) + r' \\')
    lines += [r'\midrule', 'All nine & ' + ' & '.join(f'{ranks[m].mean():.2f}' for m in methods) + r' \\',
              r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    path.write_text('\n'.join(lines))
    return {'avg_rank': ranks.mean().round(3).to_dict(), 'by_task': by_task.round(3).to_dict(orient='index')}


# ----------------------------------------------------------------------------- figures

def _curves(history: pd.DataFrame) -> pd.DataFrame:
    h = history.sort_values(['dataset', 'method', 'fold', 'iter']).copy()
    h['step'] = h.groupby(['dataset', 'method', 'fold']).cumcount() + 1
    return h.groupby(['dataset', 'method', 'step'])['best_so_far'].mean().reset_index()


def fig_cd(results, fig_dir, alpha):
    for model in ['svm', 'mlp', 'pooled']:
        r = results if model == 'pooled' else results[results['model'] == model]
        if model == 'pooled':
            r = r.assign(dataset=r['model'] + ':' + r['dataset'])
        r = r[r['method'].isin(MAIN)].assign(method=lambda f: f['method'].map(NAMES))
        # The column name becomes the diagram's title, so give it a readable one.
        r = r.rename(columns={'test_score': 'outer-test score'})
        if r['dataset'].nunique() > 1:
            plot_critical_difference_diagram(r, 'outer-test score', alpha, fig_dir / f'cd_{model}.pdf')


def fig_anytime(results, history, fig_dir):
    models = [m for m in ['svm', 'mlp'] if m in set(history['model'])]
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 3.6), sharey=True, squeeze=False)
    out = {}
    for ax, model in zip(axes[0], models):
        h = history[(history['model'] == model) & history['method'].isin(MAIN)]
        c = _curves(h)
        wide = c.pivot_table(index=['dataset', 'step'], columns='method', values='best_so_far').dropna()
        ranks = wide.rank(axis=1, ascending=False).groupby('step').mean()
        out[model] = ranks.iloc[-1].round(3).to_dict()
        for m in [x for x in MAIN if x in ranks.columns]:
            ax.plot(ranks.index, ranks[m], label=NAMES[m], color=COLORS[m], lw=1.6 if m == 'ashet_race' else 1.1)
        ax.set_title(MODEL_TITLE[model])
        ax.set_xlabel('Evaluations')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Average rank of reported\nincumbent score (lower is better)')
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'anytime_rank.pdf')
    plt.close(fig)
    return out


def fig_convergence(history, fig_dir):
    models = [m for m in ['svm', 'mlp'] if m in set(history['model'])]
    ds = [d for d in CONVERGENCE_DATASETS if d in set(history['dataset'])]
    fig, axes = plt.subplots(len(models), len(ds), figsize=(2.5 * len(ds), 2.3 * len(models)), squeeze=False)
    for i, model in enumerate(models):
        c = _curves(history[(history['model'] == model) & history['method'].isin(MAIN)])
        for j, d in enumerate(ds):
            ax = axes[i][j]
            for m in MAIN:
                s = c[(c['dataset'] == d) & (c['method'] == m)]
                ax.plot(s['step'], s['best_so_far'], color=COLORS[m], label=NAMES[m], lw=1.5 if m == 'ashet_race' else 1.0)
            if i == 0:
                ax.set_title(d.replace('_', ' '), fontsize=8)
            if j == 0:
                ax.set_ylabel(MODEL_TITLE[model], fontsize=9)
            ax.tick_params(labelsize=6)
            ax.grid(alpha=0.3)
    axes[-1][0].set_xlabel('Evaluations', fontsize=8)
    axes[0][-1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / 'convergence.pdf')
    plt.close(fig)


def fig_probs(history, fig_dir):
    cols = ['pG', 'pL', 'pR', 'pC']
    h = history[history['method'] == 'adaptive_ashet']
    models = [m for m in ['svm', 'mlp'] if m in set(h['model'])]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.2), sharey=True, squeeze=False)
    out = {}
    for ax, model in zip(axes[0], models):
        mean = h[h['model'] == model].groupby('iter')[cols].mean()
        T = mean.index.max()
        out[model] = {'last_third': mean[mean.index > 2 * T / 3].mean().round(3).to_dict(),
                      'first_third': mean[mean.index <= T / 3].mean().round(3).to_dict(),
                      'min_prob': float(h[h['model'] == model][cols].min().min())}
        for col in cols:
            ax.plot(mean.index, mean[col], label=col[1])
        ax.axhline(0.25, color='grey', ls=':', lw=0.8)
        ax.set_title(MODEL_TITLE[model])
        ax.set_xlabel('Iteration $t$')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Mean $p_t(a)$')
    axes[0][-1].legend(frameon=False, title='Action')
    fig.tight_layout()
    fig.savefig(fig_dir / 'action_probabilities.pdf')
    plt.close(fig)
    shares = (h[h['iter'] > 5].groupby(['model', 'action']).size() / h[h['iter'] > 5].groupby('model').size()).round(3)
    out['shares_after_burnin'] = {f'{a}_{b}': v for (a, b), v in shares.items()}
    return out


def fig_p0(p0: pd.DataFrame, fig_dir):
    mean = p0.groupby(['dataset', 'p0'])['test_score'].mean().unstack('p0').dropna()
    vals = list(mean.columns)
    dev = mean.sub(mean.mean(axis=1), axis=0)
    ranks = mean.rank(axis=1, ascending=False).mean()
    chi2, p = stats.friedmanchisquare(*[mean[c] for c in vals])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.3))
    for d in dev.index:
        a1.plot(vals, dev.loc[d], color='grey', alpha=0.5, lw=0.8)
    a1.plot(vals, dev.mean(), color='C0', lw=2, marker='o', label='Mean over datasets')
    a1.axhline(0, color='black', lw=0.5)
    a1.set_xlabel('Initial global probability $p_0(G)$')
    a1.set_ylabel('Deviation from dataset mean')
    a1.legend(frameon=False, fontsize=8)
    a2.plot(vals, ranks.values, marker='o')
    a2.set_xlabel('Initial global probability $p_0(G)$')
    a2.set_ylabel('Average Friedman rank')
    a2.set_title(f'Friedman $p={p:.2f}$', fontsize=9)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / 'ablation_p0.pdf')
    plt.close(fig)
    return {'means': mean.mean().round(4).to_dict(), 'spread': float(mean.mean().max() - mean.mean().min()),
            'friedman_chi2': float(chi2), 'friedman_p': float(p), 'n': int(len(mean)),
            'max_abs_dev': float(dev.abs().max().max())}


def race_diagnostics(history: pd.DataFrame, results: pd.DataFrame, fig_dir) -> dict:
    """How often the final race changed the configuration ASHET-R returns."""
    h = history[history['method'] == 'ashet_race'].copy()
    rows = []
    for (model, d, fold), g in h.groupby(['model', 'dataset', 'fold']):
        g = g.sort_values('iter')
        search = g[g['action'] != 'R']
        if search.empty or (g['action'] == 'R').sum() == 0:
            continue
        pre = search.loc[search['score_mean'].idxmax(), 'config']
        # ASHET-R returns the configuration with the highest pooled mean over the whole archive
        # (equal-size evaluation blocks, so the pooled mean is the mean of the block means).
        sc = g.groupby('config')['score_mean'].agg(['mean', 'size'])
        final = sc['mean'].idxmax()
        first = search.groupby('config')['score_mean'].first()
        rows.append({'model': model, 'dataset': d, 'fold': fold, 'changed': pre != final,
                     'pre_score': float(first.get(pre, np.nan)), 'final_pooled': float(sc.loc[final, 'mean'])})
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    out = {'changed_rate': df.groupby('model')['changed'].mean().round(3).to_dict(),
           'drop_from_first_to_pooled': (df['pre_score'] - df['final_pooled']).groupby(df['model']).mean().round(4).to_dict()}
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    by = df.groupby(['model'])['changed'].mean()
    ax.bar([MODEL_TITLE[m] for m in by.index], by.values, color='C0')
    ax.set_ylabel('Share of tuning runs where the race\nchanged the returned configuration')
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(fig_dir / 'race_diagnostics.pdf')
    plt.close(fig)
    return out


def main():
    a = _args()
    out = a.output_dir or (a.suite_dir / 'manuscript')
    fig_dir, tab_dir = out / 'figures', out / 'tables'
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(a.suite_dir / 'results.csv')
    history = pd.read_csv(a.suite_dir / 'history.csv')
    S = {}

    for model in sorted(results['model'].unique()):
        results_table(results, model, tab_dir / f'results_{model}.tex')
    for model in ['svm', 'mlp', 'pooled']:
        r = results if model == 'pooled' else results[results['model'] == model]
        if model == 'pooled':
            r = r.assign(dataset=r['model'] + ':' + r['dataset'])
        mat = matrix(r, MAIN)
        S[f'main_{model}'] = test_block(mat, 'ashet_race', a.alpha)
        task_of = r.groupby('dataset')['task'].first()
        S[f'main_{model}']['avg_rank_by_task'] = mat.rank(axis=1, ascending=False).groupby(task_of).mean().round(3).to_dict(orient='index')
    S['variants'] = variants_table(results, tab_dir / 'variants.tex', a.alpha)
    S['dev'] = dev_table(a.dev_dir, tab_dir / 'dev_suite.tex')
    gap = (results['inner_best_score'] - results['test_score']).groupby([results['model'], results['method']]).mean()
    S['optimism_gap'] = {f'{mo}:{me}': round(float(v), 4) for (mo, me), v in gap.items()}
    best_raw = (history.groupby(['model', 'dataset', 'fold', 'method'])['score_mean'].max()
                .groupby(['model', 'dataset', 'method']).mean().unstack('method'))
    S['search_quality_rank'] = best_raw[[m for m in MAIN if m in best_raw.columns]].rank(axis=1, ascending=False).mean().round(3).to_dict()

    fig_cd(results, fig_dir, a.alpha)
    S['anytime_final_rank'] = fig_anytime(results, history, fig_dir)
    fig_convergence(history, fig_dir)
    S['controller'] = fig_probs(history, fig_dir)
    S['race'] = race_diagnostics(history, results, fig_dir)
    if (a.suite_dir / 'p0_results.csv').exists():
        S['p0'] = fig_p0(pd.read_csv(a.suite_dir / 'p0_results.csv'), fig_dir)
    S['n_datasets'] = results.groupby('model')['dataset'].nunique().to_dict()
    S['tasks'] = results.groupby('task')['dataset'].nunique().to_dict()

    (out / 'stats.json').write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(S, indent=1, default=float)[:6000])
    print(f'Assets written to {out.resolve()}')


if __name__ == '__main__':
    main()
