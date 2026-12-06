import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_EXAMPLE_RESULTS_DIR = Path(__file__).resolve().parents[1] / 'output'


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plot benchmark results across datasets and HPO methods.',
    )
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=None,
        help='Directory containing *_results.csv and *_history.csv files. If omitted, the tool tries to auto-detect one.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Directory where figures are written (default: <results-dir>/plots).',
    )
    parser.add_argument(
        '--metric',
        default='test_accuracy',
        help='Column from the results CSV to compare across datasets.',
    )
    parser.add_argument(
        '--history-metric',
        default='best_so_far',
        help='Column from the history CSV to plot over iterations.',
    )
    parser.add_argument(
        '--format',
        default='png',
        help='Image format/extension used when saving figures (default: png).',
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.05,
        help='Significance level for Friedman/Nemenyi tests and the critical difference diagram.',
    )
    return parser.parse_args()


def _looks_like_results_dir(path: Path) -> bool:
    return path.exists() and any(path.rglob('*_results.csv')) and any(path.rglob('*_history.csv'))


def _resolve_results_dir(requested: Path | None) -> Path:
    if requested is not None:
        return requested

    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        Path.cwd(),
        Path.cwd() / 'output',
        repo_root / 'output',
        DEFAULT_EXAMPLE_RESULTS_DIR,
    ]
    for candidate in candidates:
        if _looks_like_results_dir(candidate):
            return candidate

    raise FileNotFoundError(
        'Could not auto-detect a results directory. Pass --results-dir explicitly with a folder containing *_results.csv and *_history.csv files.'
    )


def _load_csv_group(
    results_dir: Path,
    pattern: str,
    exclude_substrings: list[str] | None = None,
) -> pd.DataFrame:
    # Search recursively so method-specific subdirectories (for example smac3_output)
    # are included in aggregate plotting.
    paths = sorted(results_dir.rglob(pattern))
    if exclude_substrings:
        paths = [
            path for path in paths
            if all(token.lower() not in str(path).lower() for token in exclude_substrings)
        ]
    if not paths:
        raise FileNotFoundError(f'No files matching {pattern!r} were found in {results_dir}.')
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame['source_file'] = path.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _dataset_method_matrix(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    _require_columns(results, {'dataset', 'method', metric}, 'results data')
    grouped = (
        results.groupby(['dataset', 'method'], dropna=False)[metric]
        .mean()
        .reset_index()
    )
    pivot = grouped.pivot(index='dataset', columns='method', values=metric)
    pivot = pivot.dropna(axis=0, how='any')
    if pivot.empty:
        raise ValueError('No complete dataset rows found for all methods; cannot run Friedman/Nemenyi tests.')
    return pivot


def _compute_friedman_nemenyi(results: pd.DataFrame, metric: str, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    pivot = _dataset_method_matrix(results, metric)
    methods = list(pivot.columns)
    k = len(methods)
    n = len(pivot.index)
    if k < 2:
        raise ValueError('Friedman test requires at least two methods.')
    if n < 2:
        raise ValueError('Friedman test requires at least two datasets (blocks).')

    ranks = pivot.rank(axis=1, method='average', ascending=False)
    avg_ranks = ranks.mean(axis=0)

    statistic, p_value = stats.friedmanchisquare(*[pivot[method].to_numpy() for method in methods])

    se = np.sqrt(k * (k + 1) / (6.0 * n))
    q_alpha = stats.studentized_range.isf(alpha, k, np.inf) / np.sqrt(2.0)
    critical_difference = float(q_alpha * se)

    friedman_table = pd.DataFrame(
        [{
            'metric': metric,
            'alpha': alpha,
            'n_datasets': n,
            'n_methods': k,
            'friedman_chi_square': float(statistic),
            'friedman_p_value': float(p_value),
            'critical_difference': critical_difference,
        }]
    )

    posthoc_rows = []
    for m1, m2 in itertools.combinations(methods, 2):
        diff = float(abs(avg_ranks[m1] - avg_ranks[m2]))
        q_stat = diff / se
        p_nemenyi = float(stats.studentized_range.sf(q_stat * np.sqrt(2.0), k, np.inf))
        posthoc_rows.append({
            'method_a': m1,
            'method_b': m2,
            'avg_rank_a': float(avg_ranks[m1]),
            'avg_rank_b': float(avg_ranks[m2]),
            'abs_rank_diff': diff,
            'q_stat': float(q_stat),
            'p_value_nemenyi': p_nemenyi,
            'significant': bool(diff > critical_difference),
        })
    posthoc_table = pd.DataFrame(posthoc_rows).sort_values('p_value_nemenyi', ignore_index=True)
    return friedman_table, posthoc_table, critical_difference


def plot_critical_difference_diagram(results: pd.DataFrame, metric: str, alpha: float, output_path: Path) -> None:
    pivot = _dataset_method_matrix(results, metric)
    methods = list(pivot.columns)
    k = len(methods)
    n = len(pivot.index)
    ranks = pivot.rank(axis=1, method='average', ascending=False)
    avg_ranks = ranks.mean(axis=0).sort_values()

    se = np.sqrt(k * (k + 1) / (6.0 * n))
    q_alpha = stats.studentized_range.isf(alpha, k, np.inf) / np.sqrt(2.0)
    cd = float(q_alpha * se)

    ordered_methods = list(avg_ranks.index)
    ordered_ranks = [float(avg_ranks[m]) for m in ordered_methods]

    intervals: list[tuple[int, int]] = []
    for i in range(len(ordered_methods)):
        farthest = i
        for j in range(i + 1, len(ordered_methods)):
            if ordered_ranks[j] - ordered_ranks[i] <= cd:
                farthest = j
            else:
                break
        if farthest > i:
            candidate = (i, farthest)
            if not any(start <= candidate[0] and end >= candidate[1] for start, end in intervals):
                intervals.append(candidate)

    fig_height = max(4.0, 2.0 + 0.45 * len(ordered_methods))
    fig, ax = plt.subplots(figsize=(10.5, fig_height), constrained_layout=True)
    y_top = 1.0 + 0.18 * max(1, len(intervals))

    ax.hlines(1.0, 1, k, color='black', linewidth=1.2)
    for r in range(1, k + 1):
        ax.vlines(r, 0.97, 1.03, color='black', linewidth=1)
        ax.text(r, 0.95, str(r), ha='center', va='top', fontsize=9)

    for idx, (method, rank_value) in enumerate(zip(ordered_methods, ordered_ranks)):
        y_label = 0.82 - 0.06 * idx
        ax.vlines(rank_value, y_label + 0.02, 1.0, color='black', linewidth=1)
        ax.plot(rank_value, 1.0, marker='o', color=f'C{idx % 10}', markersize=5)
        ax.text(rank_value, y_label, f'{method} ({rank_value:.2f})', ha='center', va='top', fontsize=9)

    for level, (start_idx, end_idx) in enumerate(intervals):
        y = 1.08 + 0.08 * level
        start_rank = ordered_ranks[start_idx]
        end_rank = ordered_ranks[end_idx]
        ax.hlines(y, start_rank, end_rank, color='black', linewidth=2)

    ax.hlines(y_top, 1.0, 1.0 + cd, color='black', linewidth=2)
    ax.vlines([1.0, 1.0 + cd], y_top - 0.02, y_top + 0.02, color='black', linewidth=1)
    ax.text(1.0 + cd / 2.0, y_top + 0.03, f'CD={cd:.3f} (alpha={alpha:.2f})', ha='center', va='bottom', fontsize=10)

    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(0.2, y_top + 0.15)
    ax.set_title(f'Critical Difference Diagram ({metric}, N={n} datasets)')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_global_search_ablation(results: pd.DataFrame, history: pd.DataFrame, metric: str, output_dir: Path, image_format: str) -> list[Path]:
    generated = []
    if not history.empty and {'ablation_global_p0', 'iter', 'best_so_far'}.issubset(history.columns):
        converged = (
            history.groupby(['ablation_global_p0', 'iter'])['best_so_far']
            .agg(['mean', 'std'])
            .reset_index()
            .sort_values(['ablation_global_p0', 'iter'])
        )
        fig, ax = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
        for idx, p0 in enumerate(sorted(converged['ablation_global_p0'].unique())):
            subset = converged.loc[converged['ablation_global_p0'] == p0]
            color = f'C{idx % 10}'
            ax.plot(subset['iter'], subset['mean'], color=color, linewidth=2, label=f'p0(G)={p0:.2f}')
            std = subset['std'].fillna(0.0)
            ax.fill_between(subset['iter'], subset['mean'] - std, subset['mean'] + std, color=color, alpha=0.12)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('best_so_far')
        ax.set_title('Adaptive global-search ablation: convergence by initial p0(G)')
        ax.grid(alpha=0.25)
        ax.legend(title='Initial global-search probability')
        out = output_dir / f'global_search_ablation_convergence.{image_format}'
        fig.savefig(out, dpi=180)
        plt.close(fig)
        generated.append(out)

    if not results.empty and {'ablation_global_p0', 'dataset', 'method', metric}.issubset(results.columns):
        summary = (
            results.groupby(['ablation_global_p0', 'dataset'])[metric]
            .mean()
            .groupby('ablation_global_p0')
            .agg(['mean', 'std'])
            .reset_index()
            .sort_values('ablation_global_p0')
        )
        fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
        ax.errorbar(
            summary['ablation_global_p0'],
            summary['mean'],
            yerr=summary['std'].fillna(0.0),
            fmt='o-',
            capsize=4,
            linewidth=2,
        )
        ax.set_xlabel('Initial global-search probability p0(G)')
        ax.set_ylabel(f'Mean dataset-level {metric}')
        ax.set_title('Global-search ablation: final performance vs initial p0(G)')
        ax.grid(alpha=0.25)
        out = output_dir / f'global_search_ablation_final_{metric}.{image_format}'
        fig.savefig(out, dpi=180)
        plt.close(fig)
        generated.append(out)

    return generated


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f'{label} is missing required columns: {missing}')


def _prepare_history_metric(history: pd.DataFrame, metric: str) -> pd.DataFrame:
    _require_columns(history, {'dataset', 'method', 'iter'}, 'history data')

    if metric != 'best_so_far':
        _require_columns(history, {metric}, 'history data')
        return history

    _require_columns(history, {'score_mean'}, 'history data')

    prepared = history.copy()
    if 'best_so_far' not in prepared.columns:
        prepared['best_so_far'] = np.nan

    run_columns = [
        column for column in ('dataset', 'method', 'fold', 'repeat')
        if column in prepared.columns
    ]
    prepared = prepared.sort_values(run_columns + ['iter']).copy()
    derived_best = prepared.groupby(run_columns, dropna=False)['score_mean'].cummax()
    missing_best = prepared['best_so_far'].isna()
    prepared.loc[missing_best, 'best_so_far'] = derived_best.loc[missing_best]
    return prepared


def plot_metric_by_dataset(results: pd.DataFrame, metric: str, output_path: Path) -> None:
    _require_columns(results, {'dataset', 'method', metric}, 'results data')

    datasets = list(dict.fromkeys(results['dataset']))
    methods = list(dict.fromkeys(results['method']))
    fig_width = max(8.0, 2.8 * len(datasets))
    fig, ax = plt.subplots(figsize=(fig_width, 5.5), constrained_layout=True)

    base_positions = np.arange(len(datasets), dtype=float)
    width = 0.8 / max(len(methods), 1)

    for method_index, method in enumerate(methods):
        positions = base_positions - 0.4 + width / 2 + method_index * width
        grouped_values = []
        mean_points_x = []
        mean_points_y = []
        for dataset_index, dataset in enumerate(datasets):
            values = results.loc[
                (results['dataset'] == dataset) & (results['method'] == method),
                metric,
            ].dropna()
            if values.empty:
                continue
            grouped_values.append(values.to_numpy())
            mean_points_x.append(positions[dataset_index])
            mean_points_y.append(values.mean())

        if not grouped_values:
            continue

        valid_positions = [mean_points_x[i] for i in range(len(grouped_values))]
        box = ax.boxplot(
            grouped_values,
            positions=valid_positions,
            widths=width * 0.9,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
        )
        color = f'C{method_index % 10}'
        for patch in box['boxes']:
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for median in box['medians']:
            median.set_color(color)
            median.set_linewidth(2)

        ax.scatter(mean_points_x, mean_points_y, color=color, s=30, label=method, zorder=3)

    ax.set_xticks(base_positions)
    ax.set_xticklabels(datasets, rotation=20, ha='right')
    ax.set_ylabel(metric)
    ax.set_title(f'{metric} by dataset and method')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(title='Method')
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_metric_heatmap(results: pd.DataFrame, metric: str, output_path: Path) -> None:
    _require_columns(results, {'dataset', 'method', metric}, 'results data')

    pivot = results.pivot_table(index='dataset', columns='method', values=metric, aggfunc='mean')
    fig_width = max(6.0, 1.8 * max(len(pivot.columns), 1))
    fig_height = max(4.0, 1.2 * max(len(pivot.index), 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)

    image = ax.imshow(pivot.to_numpy(), aspect='auto', cmap='viridis')
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha='right')
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(f'Mean {metric} across datasets and methods')

    for row_index in range(len(pivot.index)):
        for col_index in range(len(pivot.columns)):
            value = pivot.iat[row_index, col_index]
            if pd.notna(value):
                ax.text(col_index, row_index, f'{value:.3f}', ha='center', va='center', color='white', fontsize=9)

    fig.colorbar(image, ax=ax, label=metric)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_convergence_by_dataset(history: pd.DataFrame, metric: str, output_path: Path) -> None:
    history = _prepare_history_metric(history, metric)
    _require_columns(history, {'dataset', 'method', 'iter', metric}, 'history data')

    datasets = list(dict.fromkeys(history['dataset']))
    methods = list(dict.fromkeys(history['method']))
    fig, axes = plt.subplots(
        len(datasets),
        1,
        figsize=(9, max(3.5, 3.2 * len(datasets))),
        sharex=False,
        constrained_layout=True,
    )
    if len(datasets) == 1:
        axes = [axes]

    for axis, dataset in zip(axes, datasets):
        subset = history.loc[history['dataset'] == dataset]
        for method_index, method in enumerate(methods):
            method_subset = subset.loc[subset['method'] == method]
            if method_subset.empty:
                continue
            aggregated = method_subset.groupby('iter')[metric].agg(['mean', 'std']).reset_index()
            color = f'C{method_index % 10}'
            axis.plot(aggregated['iter'], aggregated['mean'], color=color, linewidth=2, label=method)
            std = aggregated['std'].fillna(0.0)
            axis.fill_between(
                aggregated['iter'],
                aggregated['mean'] - std,
                aggregated['mean'] + std,
                color=color,
                alpha=0.15,
            )
        axis.set_title(dataset)
        axis.set_ylabel(metric)
        axis.grid(alpha=0.25)
        axis.legend(title='Method')

    axes[-1].set_xlabel('Iteration')
    fig.suptitle(f'Convergence by dataset using {metric}', fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def generate_plots(
    results_dir: Path,
    output_dir: Path | None = None,
    metric: str = 'test_accuracy',
    history_metric: str = 'best_so_far',
    image_format: str = 'png',
    alpha: float = 0.05,
) -> Path:
    output_dir = output_dir or (results_dir / 'plots')
    output_dir.mkdir(parents=True, exist_ok=True)

    results = _load_csv_group(results_dir, '*_results.csv', exclude_substrings=['ablation'])
    history = _load_csv_group(results_dir, '*_history.csv', exclude_substrings=['ablation'])

    plot_metric_by_dataset(results, metric, output_dir / f'metric_by_dataset.{image_format}')
    plot_metric_heatmap(results, metric, output_dir / f'metric_heatmap.{image_format}')
    plot_convergence_by_dataset(history, history_metric, output_dir / f'convergence_by_dataset.{image_format}')

    friedman_table, nemenyi_table, _ = _compute_friedman_nemenyi(results, metric, alpha)
    friedman_table.to_csv(output_dir / f'friedman_{metric}.csv', index=False)
    nemenyi_table.to_csv(output_dir / f'nemenyi_posthoc_{metric}.csv', index=False)
    plot_critical_difference_diagram(
        results=results,
        metric=metric,
        alpha=alpha,
        output_path=output_dir / f'critical_difference_{metric}.{image_format}',
    )

    ablation_results_path = results_dir / 'adaptive_global_p0_ablation_results.csv'
    ablation_history_path = results_dir / 'adaptive_global_p0_ablation_history.csv'
    if ablation_results_path.exists() and ablation_history_path.exists():
        ablation_results = pd.read_csv(ablation_results_path)
        ablation_history = pd.read_csv(ablation_history_path)
        plot_global_search_ablation(
            results=ablation_results,
            history=ablation_history,
            metric=metric,
            output_dir=output_dir,
            image_format=image_format,
        )

    return output_dir


def main() -> None:
    args = _parse_args()
    results_dir = _resolve_results_dir(args.results_dir)
    output_dir = generate_plots(
        results_dir=results_dir,
        output_dir=args.output_dir,
        metric=args.metric,
        history_metric=args.history_metric,
        image_format=args.format,
        alpha=args.alpha,
    )

    print(f'Plots written to {output_dir.resolve()}')


if __name__ == '__main__':
    main()