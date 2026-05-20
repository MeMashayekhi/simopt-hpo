import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def _load_csv_group(results_dir: Path, pattern: str) -> pd.DataFrame:
    # Search recursively so method-specific subdirectories (for example smac3_output)
    # are included in aggregate plotting.
    paths = sorted(results_dir.rglob(pattern))
    if not paths:
        raise FileNotFoundError(f'No files matching {pattern!r} were found in {results_dir}.')
    frames = [pd.read_csv(path) for path in paths]
    return pd.concat(frames, ignore_index=True)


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
) -> Path:
    output_dir = output_dir or (results_dir / 'plots')
    output_dir.mkdir(parents=True, exist_ok=True)

    results = _load_csv_group(results_dir, '*_results.csv')
    history = _load_csv_group(results_dir, '*_history.csv')

    plot_metric_by_dataset(results, metric, output_dir / f'metric_by_dataset.{image_format}')
    plot_metric_heatmap(results, metric, output_dir / f'metric_heatmap.{image_format}')
    plot_convergence_by_dataset(history, history_metric, output_dir / f'convergence_by_dataset.{image_format}')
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
    )

    print(f'Plots written to {output_dir.resolve()}')


if __name__ == '__main__':
    main()