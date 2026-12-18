
import argparse
import json
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

# Pin BLAS/OpenMP threads to 1 *before* importing numpy/scikit-learn so that
# parallelism comes from the dataset/CV/SMAC worker pools rather than nested
# BLAS threads. Without this, each model fit can spawn its own thread pool and
# oversubscribe the cores, which slows the whole benchmark down.
for _blas_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_blas_var, '1')

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_digits, load_iris, load_wine, make_classification, make_moons
from sklearn.preprocessing import LabelEncoder

from simopt_hpo.config import MLP_SPACE, SVC_SPACE
from simopt_hpo.optimizers import (
    mlp_builder,
    nested_cv_benchmark,
    repeated_holdout_benchmark,
    summarize_results,
    svc_builder,
)
from plot_results import generate_plots

log = logging.getLogger(__name__)

ALL_METHODS = ['adaptive_ashet', 'ashet_logfloor', 'ashet_race', 'ashet_tpe_crn', 'ashet_tpe', 'ashet_crn', 'ashet_v2', 'random_search', 'optuna_tpe', 'bohb', 'dehb', 'smac3']
COMPREHENSIVE_METHODS = ['adaptive_ashet', 'random_search', 'optuna_tpe', 'bohb']
if sys.version_info < (3, 13):
    COMPREHENSIVE_METHODS.append('dehb')
COMPREHENSIVE_METHODS.append('smac3')


@dataclass(frozen=True)
class DatasetSpec:
    label: str
    openml_ids: tuple[int, ...]
    aliases: tuple[str, ...]


TABULAR_DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec('balance_scale', (11,), ('balance-scale',)),
    DatasetSpec('banknote_authentication', (1462,), ('banknote-authentication', 'banknote')),
    DatasetSpec('blood_transfusion', (1464,), ('blood-transfusion-service-center',)),
    DatasetSpec('climate', (1467,), ('climate-model-simulation-crashes', 'climate-model-crashes')),
    DatasetSpec('contraceptive_method', (23,), ('contraceptive-method-choice', 'cmc')),
    DatasetSpec('electricity_grid_stability', (151,), ('electricity', 'electricity-grid-stability')),
    DatasetSpec('letter_recognition', (6,), ('letter', 'letter-recognition')),
    DatasetSpec('magic_gamma_telescope', (1120,), ('MagicTelescope', 'magic04')),
    DatasetSpec('seeds', (1499,), ('seeds',)),
    DatasetSpec('spambase', (44,), ('spambase',)),
    DatasetSpec('wall_following_robot', (1497,), ('wall-robot-navigation', 'wall-following-robot-navigation')),
    DatasetSpec('wholesale_customers', (1511,), ('wholesale-customers',)),
)

ALL_DATASET_LABELS = [d.label for d in TABULAR_DATASETS]


# Small offline inputs for trying ASHET without downloading anything from OpenML.
# Each loader returns (X, y) with an integer-encoded target.
def _sklearn_loader(loader):
    return lambda: tuple(loader(return_X_y=True))


EXAMPLE_LOADERS = {
    'iris': _sklearn_loader(load_iris),
    'wine': _sklearn_loader(load_wine),
    'breast_cancer': _sklearn_loader(load_breast_cancer),
    'digits': _sklearn_loader(load_digits),
    # Noisy labels (flip_y) make the objective stochastic, which is the setting ASHET targets.
    'synthetic_noisy': lambda: make_classification(
        n_samples=800, n_features=20, n_informative=6, n_redundant=4,
        flip_y=0.15, class_sep=0.8, random_state=0),
    'synthetic_moons': lambda: make_moons(n_samples=600, noise=0.3, random_state=0),
}
EXAMPLE_DATASET_LABELS = list(EXAMPLE_LOADERS)
PROFILE_DEFAULTS = {
    'standard': {
        'methods': ['adaptive_ashet', 'random_search'],
        'datasets': ALL_DATASET_LABELS,
        'svc_outer_splits': 5,
        'svc_inner_splits': 3,
        'svc_n_iter': 30,
        'svc_inner_repeats': 1,
        'svc_seed': 42,
        'svc_metric': 'accuracy',
        'mlp_n_repeats': 5,
        'mlp_test_size': 0.2,
        'mlp_inner_splits': 3,
        'mlp_n_iter': 20,
        'mlp_inner_repeats': 1,
        'mlp_seed': 123,
        'mlp_metric': 'accuracy',
    },
    'examples': {
        # ASHET only, on the offline example inputs, with a small budget.
        # Add your own data with --csv PATH TARGET_COLUMN.
        'methods': ['adaptive_ashet'],
        'datasets': EXAMPLE_DATASET_LABELS,
        'svc_outer_splits': 3,
        'svc_inner_splits': 3,
        'svc_n_iter': 20,
        'svc_inner_repeats': 1,
        'svc_seed': 42,
        'svc_metric': 'balanced_accuracy',
        'mlp_n_repeats': 3,
        'mlp_test_size': 0.2,
        'mlp_inner_splits': 3,
        'mlp_n_iter': 15,
        'mlp_inner_repeats': 1,
        'mlp_seed': 123,
        'mlp_metric': 'balanced_accuracy',
    },
    'comprehensive': {
        'methods': COMPREHENSIVE_METHODS,
        'datasets': ALL_DATASET_LABELS,
        'svc_outer_splits': 10,
        'svc_inner_splits': 5,
        'svc_n_iter': 100,
        'svc_inner_repeats': 2,
        'svc_seed': 42,
        'svc_metric': 'balanced_accuracy',
        'mlp_n_repeats': 10,
        'mlp_test_size': 0.2,
        'mlp_inner_splits': 5,
        'mlp_n_iter': 75,
        'mlp_inner_repeats': 2,
        'mlp_seed': 123,
        'mlp_metric': 'balanced_accuracy',
    },
    'comprehensive_fast': {
        # Same method set and validation design as 'comprehensive', but with a
        # lighter inner budget so the expensive optimizers (SMAC3/BOHB) finish
        # in hours rather than days. Use this for iteration; switch back to
        # 'comprehensive' for the final manuscript numbers.
        'methods': COMPREHENSIVE_METHODS,
        'datasets': ALL_DATASET_LABELS,
        'svc_outer_splits': 5,
        'svc_inner_splits': 3,
        'svc_n_iter': 60,
        'svc_inner_repeats': 1,
        'svc_seed': 42,
        'svc_metric': 'balanced_accuracy',
        'mlp_n_repeats': 5,
        'mlp_test_size': 0.2,
        'mlp_inner_splits': 3,
        'mlp_n_iter': 50,
        'mlp_inner_repeats': 1,
        'mlp_seed': 123,
        'mlp_metric': 'balanced_accuracy',
    },
}

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'output'


def _slugify(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_')

def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def _write_csv_batch_atomic(rows: list[tuple[pd.DataFrame, Path]], max_workers: int = 3) -> None:
    if not rows:
        return
    if len(rows) == 1:
        frame, path = rows[0]
        _write_csv_atomic(frame, path)
        return
    with ThreadPoolExecutor(max_workers=min(max_workers, len(rows))) as executor:
        futures = [executor.submit(_write_csv_atomic, frame, path) for frame, path in rows]
        for future in as_completed(futures):
            future.result()


def _write_dataset_checkpoint(
    output_dir: Path,
    phase: str,
    dataset_label: str,
    results: pd.DataFrame,
    history: pd.DataFrame,
) -> None:
    checkpoint_dir = output_dir / 'checkpoints' / phase
    safe_label = _slugify(dataset_label)
    _write_csv_batch_atomic([
        (results, checkpoint_dir / f'{safe_label}__results_checkpoint.csv'),
        (history, checkpoint_dir / f'{safe_label}__history_checkpoint.csv'),
        (summarize_results(results), checkpoint_dir / f'{safe_label}__summary_checkpoint.csv'),
    ])


def _write_phase_checkpoint_snapshot(
    output_dir: Path,
    phase: str,
    results_frames: list[pd.DataFrame],
    history_frames: list[pd.DataFrame],
) -> None:
    checkpoint_dir = output_dir / 'checkpoints' / phase
    rows_to_write: list[tuple[pd.DataFrame, Path]] = []
    if results_frames:
        combined_results = pd.concat(results_frames, ignore_index=True)
        rows_to_write.append((combined_results, checkpoint_dir / 'all_datasets__results_checkpoint.csv'))
        rows_to_write.append((summarize_results(combined_results), checkpoint_dir / 'all_datasets__summary_checkpoint.csv'))
    if history_frames:
        combined_history = pd.concat(history_frames, ignore_index=True)
        rows_to_write.append((combined_history, checkpoint_dir / 'all_datasets__history_checkpoint.csv'))
    _write_csv_batch_atomic(rows_to_write)


def _order_methods(methods: list[str]) -> list[str]:
    # Deduplicate (preserving first occurrence) and then schedule the most
    # expensive optimizers first. Within each per-dataset worker thread the
    # method loop runs sequentially, so running SMAC3/BOHB first keeps the
    # dataset-level worker pool saturated with heavy work early and leaves the
    # cheap methods (random/adaptive) for the straggler tail. This avoids the
    # late-run CPU drop caused by a single slow SMAC3 dataset finishing alone.
    cost_rank = {
        'smac3': 0,
        'bohb': 1,
        'dehb': 2,
        'optuna_tpe': 3,
        'adaptive_ashet': 4,
        'random_search': 5,
    }
    deduped = list(dict.fromkeys(methods))
    return sorted(deduped, key=lambda m: cost_rank.get(m, 99))


def _migrate_legacy_smac_output(output_dir: Path) -> None:
    legacy_dir = output_dir / 'smac3_output'
    target_dir = output_dir / 'checkpoints' / 'smac3_output'
    if not legacy_dir.exists():
        return
    if target_dir.exists():
        log.warning(
            f'Both legacy and checkpoint SMAC artifact directories exist. Keeping legacy directory at {legacy_dir}. '
            f'New runs will use {target_dir}.'
        )
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    legacy_dir.rename(target_dir)
    log.info(f'Moved legacy SMAC/BOHB artifacts to checkpoint directory: {target_dir}')


def _setup_logging(level: str, log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=handlers,
        format='%(asctime)s  %(levelname)-8s  %(name)s  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        force=True,
    )


def _resolve_log_file(output_dir: Path, log_file: Path | None) -> Path:
    if log_file is None:
        return output_dir / 'experiment.log'
    if log_file.is_absolute():
        return log_file
    # Keep user-provided relative log files anchored in the output directory.
    return output_dir / log_file


def _compute_parallel_workers(
    n_datasets: int,
    parallel_datasets: bool,
    parallel_cv: bool,
    dataset_workers_override: int | None = None,
    cv_workers_override: int | None = None,
) -> tuple[int, int]:
    cpu_count = max(1, os.cpu_count() or 1)
    reserve_cores = 1 if cpu_count > 2 else 0
    usable_cpus = max(1, cpu_count - reserve_cores)

    if dataset_workers_override is not None and dataset_workers_override < 1:
        raise ValueError('--dataset-workers must be >= 1')
    if cv_workers_override is not None and cv_workers_override < 1:
        raise ValueError('--cv-workers must be >= 1')

    max_dataset_workers = max(1, min(n_datasets, usable_cpus))
    if dataset_workers_override is not None:
        dataset_workers = min(dataset_workers_override, max_dataset_workers)
    else:
        dataset_workers = max_dataset_workers if parallel_datasets and n_datasets > 1 else 1

    max_cv_workers = max(1, usable_cpus // dataset_workers)
    if cv_workers_override is not None:
        cv_workers = min(cv_workers_override, max_cv_workers)
    else:
        cv_workers = max_cv_workers if parallel_cv else 1

    return dataset_workers, cv_workers


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument(
        '--preset',
        default='comprehensive',
        choices=sorted(PROFILE_DEFAULTS),
    )
    preset_args, _ = preset_parser.parse_known_args(argv)
    defaults = PROFILE_DEFAULTS[preset_args.preset]

    parser = argparse.ArgumentParser(
        description='Run HPO comparison experiments (ashet vs baselines).',
    )
    parser.add_argument(
        '--preset',
        default=preset_args.preset,
        choices=sorted(PROFILE_DEFAULTS),
        help='Experiment preset controlling default methods and evaluation budget.',
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        default=defaults['methods'],
        choices=ALL_METHODS,
        help=f"HPO methods to compare (default for preset '{preset_args.preset}': {' '.join(defaults['methods'])})",
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None,
        choices=ALL_DATASET_LABELS + EXAMPLE_DATASET_LABELS,
        help='Datasets to evaluate: the 12 OpenML datasets of the manuscript and/or the offline examples '
             f"({', '.join(EXAMPLE_DATASET_LABELS)}). Defaults to the preset's datasets, or to nothing "
             'but the --csv files when any are given.',
    )
    parser.add_argument(
        '--csv',
        nargs=2,
        action='append',
        default=[],
        metavar=('PATH', 'TARGET'),
        help='Your own dataset: a CSV file and the name of its target column. Repeatable.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help='Directory where CSV result files are written.',
    )
    parser.add_argument(
        '--log-file',
        type=Path,
        default=None,
        help='Optional path for a persistent run log (default: <output-dir>/experiment.log).',
    )
    parser.add_argument(
        '--parallel-datasets',
        dest='parallel_datasets',
        action='store_true',
        help='Run different datasets concurrently (default: enabled).',
    )
    parser.add_argument(
        '--no-parallel-datasets',
        dest='parallel_datasets',
        action='store_false',
        help='Disable parallel execution across datasets.',
    )
    parser.set_defaults(parallel_datasets=True)
    parser.add_argument(
        '--parallel-cv',
        dest='parallel_cv',
        action='store_true',
        help='Run cross-validation folds concurrently inside each evaluation (default: enabled).',
    )
    parser.add_argument(
        '--no-parallel-cv',
        dest='parallel_cv',
        action='store_false',
        help='Disable parallel execution of cross-validation folds.',
    )
    parser.set_defaults(parallel_cv=True)
    parser.add_argument(
        '--dataset-workers',
        type=int,
        default=None,
        help='Optional override for number of datasets processed in parallel.',
    )
    parser.add_argument(
        '--cv-workers',
        type=int,
        default=None,
        help='Optional override for parallel cross-validation workers per dataset task.',
    )
    parser.add_argument(
        '--smac-walltime-limit',
        type=float,
        default=None,
        help='Optional wall-clock cap (seconds) for each SMAC3/BOHB optimization run '
             '(per outer fold / holdout repeat). Bounds total runtime; SMAC returns its '
             'best-so-far configuration when the limit is reached.',
    )
    parser.add_argument(
        '--smac-trial-walltime-limit',
        type=float,
        default=None,
        help='Optional wall-clock cap (seconds) for a single SMAC3/BOHB trial evaluation. '
             'Protects against pathological configurations that train very slowly.',
    )
    parser.add_argument(
        '--smac-n-workers',
        type=int,
        default=None,
        help='Optional number of parallel SMAC3/BOHB trial workers (dask). Default 1 '
             '(serial trials; CV folds still parallelize via --cv-workers). Values > 1 '
             'enable SMAC dask parallelism and are best for single-dataset deep runs; '
             'they add dask startup/teardown overhead and are not needed when many '
             'datasets already run concurrently.',
    )
    parser.add_argument(
        '--plot-results',
        dest='plot_results',
        action='store_true',
        help='Generate comparison plots automatically after writing the CSV results (default: enabled).',
    )
    parser.add_argument(
        '--no-plot-results',
        dest='plot_results',
        action='store_false',
        help='Skip plot generation after writing the CSV results.',
    )
    parser.set_defaults(plot_results=True)
    parser.add_argument(
        '--plot-output-dir',
        type=Path,
        default=None,
        help='Directory where plots are written when --plot-results is enabled (default: <output-dir>/plots).',
    )
    parser.add_argument(
        '--plot-metric',
        default='auto',
        choices=['auto', 'test_accuracy', 'test_balanced_accuracy'],
        help='Metric used for summary plots when --plot-results is enabled.',
    )
    parser.add_argument(
        '--plot-history-metric',
        default='best_so_far',
        choices=['best_so_far', 'score_mean'],
        help='History metric used for convergence plots when --plot-results is enabled.',
    )
    parser.add_argument(
        '--plot-format',
        default='png',
        help='Image format/extension used for plots when --plot-results is enabled.',
    )
    parser.add_argument(
        '--run-global-ablation',
        dest='run_global_ablation',
        action='store_true',
        help='Run adaptive_ashet ablation over different initial global-search probabilities.',
    )
    parser.add_argument(
        '--no-run-global-ablation',
        dest='run_global_ablation',
        action='store_false',
        help='Skip adaptive_ashet global-search ablation.',
    )
    parser.set_defaults(run_global_ablation=True)
    parser.add_argument(
        '--ablation-global-p0',
        nargs='+',
        type=float,
        default=[0.20, 0.35, 0.50, 0.65, 0.80],
        help='Initial global-search probabilities for adaptive_ashet ablation.',
    )
    parser.add_argument(
        '--ablation-model',
        default='svc',
        choices=['svc', 'mlp'],
        help='Model family used for global-search ablation runs.',
    )
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='Logging verbosity (default: INFO)')

    # SVC / nested-CV arguments
    svc = parser.add_argument_group('SVC nested-CV experiment')
    svc.add_argument('--svc-outer-splits', type=int, default=defaults['svc_outer_splits'], help=f"Outer CV folds (default for preset '{preset_args.preset}': {defaults['svc_outer_splits']})")
    svc.add_argument('--svc-inner-splits', type=int, default=defaults['svc_inner_splits'], help=f"Inner CV folds (default for preset '{preset_args.preset}': {defaults['svc_inner_splits']})")
    svc.add_argument('--svc-n-iter', type=int, default=defaults['svc_n_iter'], help=f"HPO iterations for SVC (default for preset '{preset_args.preset}': {defaults['svc_n_iter']})")
    svc.add_argument('--svc-inner-repeats', type=int, default=defaults['svc_inner_repeats'], help=f"Inner CV repeats (default for preset '{preset_args.preset}': {defaults['svc_inner_repeats']})")
    svc.add_argument('--svc-seed', type=int, default=defaults['svc_seed'], help=f"Random seed for SVC experiment (default: {defaults['svc_seed']})")
    svc.add_argument('--svc-metric', default=defaults['svc_metric'], choices=['accuracy', 'balanced_accuracy'], help=f"Scoring metric for SVC (default for preset '{preset_args.preset}': {defaults['svc_metric']})")

    # MLP / repeated-holdout arguments
    mlp = parser.add_argument_group('MLP repeated-holdout experiment')
    mlp.add_argument('--mlp-n-repeats', type=int, default=defaults['mlp_n_repeats'], help=f"Number of holdout repeats (default for preset '{preset_args.preset}': {defaults['mlp_n_repeats']})")
    mlp.add_argument('--mlp-test-size', type=float, default=defaults['mlp_test_size'], help=f"Holdout test fraction (default: {defaults['mlp_test_size']})")
    mlp.add_argument('--mlp-inner-splits', type=int, default=defaults['mlp_inner_splits'], help=f"Inner CV folds (default for preset '{preset_args.preset}': {defaults['mlp_inner_splits']})")
    mlp.add_argument('--mlp-n-iter', type=int, default=defaults['mlp_n_iter'], help=f"HPO iterations for MLP (default for preset '{preset_args.preset}': {defaults['mlp_n_iter']})")
    mlp.add_argument('--mlp-inner-repeats', type=int, default=defaults['mlp_inner_repeats'], help=f"Inner CV repeats (default for preset '{preset_args.preset}': {defaults['mlp_inner_repeats']})")
    mlp.add_argument('--mlp-seed', type=int, default=defaults['mlp_seed'], help=f"Random seed for MLP experiment (default: {defaults['mlp_seed']})")
    mlp.add_argument('--mlp-metric', default=defaults['mlp_metric'], choices=['accuracy', 'balanced_accuracy'], help=f"Scoring metric for MLP (default for preset '{preset_args.preset}': {defaults['mlp_metric']})")

    args = parser.parse_args(argv)
    if args.datasets is None:
        args.datasets = [] if args.csv else list(defaults['datasets'])
    args.csv = [(Path(path), target) for path, target in args.csv]
    if not args.datasets and not args.csv:
        parser.error('No datasets selected.')
    return args


def _ensure_optional_dependencies(methods: list[str]) -> None:
    missing = []

    if any(m in methods for m in ('optuna_tpe', 'ashet_tpe', 'ashet_tpe_crn', 'ashet_race')):
        try:
            import optuna  # noqa: F401
        except ModuleNotFoundError:
            missing.append('optuna (required by optuna_tpe, ashet_tpe, ashet_tpe_crn)')

    if any(m in methods for m in ('smac3', 'bohb')):
        try:
            import smac  # noqa: F401
            import ConfigSpace  # noqa: F401
        except ModuleNotFoundError:
            missing.append('smac and ConfigSpace (required by smac3/bohb)')

    if 'dehb' in methods:
        try:
            import dehb  # noqa: F401
            import ConfigSpace  # noqa: F401
        except ModuleNotFoundError:
            missing.append('dehb and ConfigSpace (required by dehb)')

    if missing:
        joined = '; '.join(missing)
        raise ModuleNotFoundError(
            f'Missing optional optimizer dependencies: {joined}. Install them with `uv sync --extra benchmarks`.'
        )


def _coerce_openml_target(y: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f'Expected a single target column, found {y.shape[1]} columns.')
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series):
        y = y.to_numpy()
    if y.dtype.kind in {'O', 'U', 'S'}:
        return LabelEncoder().fit_transform(y.astype(str))
    return LabelEncoder().fit_transform(y)


def _to_numeric_matrix(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, np.ndarray):
        return X.astype(float)
    numeric = X.select_dtypes(include=['number']).copy()
    non_numeric = X.select_dtypes(exclude=['number'])
    if not non_numeric.empty:
        dummies = pd.get_dummies(non_numeric.astype('category'), dummy_na=True)
        numeric = pd.concat([numeric, dummies], axis=1)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median(numeric_only=True))
    return numeric.to_numpy(dtype=float)


def _fetch_dataset(spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray]:
    errors: list[str] = []

    for data_id in spec.openml_ids:
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True)
            X = _to_numeric_matrix(bunch.data)
            y = _coerce_openml_target(bunch.target)
            return X, y
        except Exception as exc:  # pragma: no cover - network/data-source dependent
            errors.append(f'data_id={data_id}: {exc}')

    for alias in spec.aliases:
        try:
            bunch = fetch_openml(name=alias, version='active', as_frame=True)
            X = _to_numeric_matrix(bunch.data)
            y = _coerce_openml_target(bunch.target)
            return X, y
        except Exception as exc:  # pragma: no cover - network/data-source dependent
            errors.append(f'name={alias}: {exc}')

    details = '; '.join(errors) if errors else 'unknown error'
    raise RuntimeError(f'Failed to load dataset {spec.label} from OpenML. Attempts: {details}')


MAX_INSTANCES = 5000


def _subsample(X: np.ndarray, y: np.ndarray, max_instances: int = MAX_INSTANCES) -> tuple[np.ndarray, np.ndarray]:
    """Stratified random subsample (seed 0) of datasets larger than ``max_instances``, as in the manuscript."""
    if len(y) <= max_instances:
        return X, y
    from sklearn.model_selection import train_test_split

    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=max_instances, stratify=y, random_state=0)
    return X_sub, y_sub


def _load_csv_dataset(path: Path, target: str) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f'Target column {target!r} not found in {path}. Columns: {list(frame.columns)}')
    frame = frame.dropna(subset=[target])
    return _to_numeric_matrix(frame.drop(columns=[target])), _coerce_openml_target(frame[target])


def _load_requested_datasets(
    dataset_labels: list[str],
    csv_datasets: list[tuple[Path, str]] | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    by_label = {spec.label: spec for spec in TABULAR_DATASETS}
    loaded = []
    for label in dataset_labels:
        if label in EXAMPLE_LOADERS:
            X, y = EXAMPLE_LOADERS[label]()
            loaded.append((label, np.asarray(X, dtype=float), _coerce_openml_target(np.asarray(y))))
        else:
            X, y = _subsample(*_fetch_dataset(by_label[label]))
            loaded.append((label, X, y))
    for path, target in csv_datasets or []:
        X, y = _load_csv_dataset(path, target)
        loaded.append((_slugify(path.stem), X, y))
    return loaded


def _write_manifest(output_dir: Path, args: argparse.Namespace, log_file: Path) -> Path:
    manifest = {
        'preset': args.preset,
        'methods': args.methods,
        'datasets': args.datasets,
        'csv_datasets': [[str(path), target] for path, target in args.csv],
        'output_dir': str(output_dir.resolve()),
        'log_file': str(log_file.resolve()),
        'log_level': args.log_level,
        'parallel': {
            'datasets': args.parallel_datasets,
            'cross_validation': args.parallel_cv,
            'dataset_workers': args.dataset_workers,
            'cv_workers': args.cv_workers,
        },
        'smac': {
            'n_workers': args.smac_n_workers,
            'walltime_limit': args.smac_walltime_limit,
            'trial_walltime_limit': args.smac_trial_walltime_limit,
        },
        'plotting': {
            'enabled': args.plot_results,
            'output_dir': str((args.plot_output_dir or (output_dir / 'plots')).resolve()),
            'metric': args.plot_metric,
            'history_metric': args.plot_history_metric,
            'format': args.plot_format,
        },
        'global_search_ablation': {
            'enabled': args.run_global_ablation,
            'global_p0': args.ablation_global_p0,
            'model': args.ablation_model,
        },
        'svc': {
            'outer_splits': args.svc_outer_splits,
            'inner_splits': args.svc_inner_splits,
            'n_iter': args.svc_n_iter,
            'inner_repeats': args.svc_inner_repeats,
            'seed': args.svc_seed,
            'metric': args.svc_metric,
        },
        'mlp': {
            'n_repeats': args.mlp_n_repeats,
            'test_size': args.mlp_test_size,
            'inner_splits': args.mlp_inner_splits,
            'n_iter': args.mlp_n_iter,
            'inner_repeats': args.mlp_inner_repeats,
            'seed': args.mlp_seed,
            'metric': args.mlp_metric,
        },
    }
    manifest_path = output_dir / 'experiment_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest_path


def main(
    datasets: list[str],
    methods: list[str],
    output_dir: Path,
    svc_outer_splits: int,
    svc_inner_splits: int,
    svc_n_iter: int,
    svc_inner_repeats: int,
    svc_seed: int,
    svc_metric: str,
    mlp_n_repeats: int,
    mlp_test_size: float,
    mlp_inner_splits: int,
    mlp_n_iter: int,
    mlp_inner_repeats: int,
    mlp_seed: int,
    mlp_metric: str,
    plot_results: bool = True,
    plot_output_dir: Path | None = None,
    plot_metric: str = 'auto',
    plot_history_metric: str = 'best_so_far',
    plot_format: str = 'png',
    run_global_ablation: bool = True,
    ablation_global_p0: list[float] | None = None,
    ablation_model: str = 'svc',
    parallel_datasets: bool = True,
    parallel_cv: bool = True,
    dataset_workers_override: int | None = None,
    cv_workers_override: int | None = None,
    smac_n_workers: int | None = None,
    smac_walltime_limit: float | None = None,
    smac_trial_walltime_limit: float | None = None,
    csv_datasets: list[tuple[Path, str]] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    _migrate_legacy_smac_output(output_dir)
    requested_methods = list(methods)
    methods = _order_methods(methods)
    if methods != requested_methods:
        log.info(f'Method list contained duplicates; preserving first occurrence order: {methods}')
    loaded_datasets = _load_requested_datasets(datasets, csv_datasets)
    dataset_workers, cv_workers = _compute_parallel_workers(
        n_datasets=len(loaded_datasets),
        parallel_datasets=parallel_datasets,
        parallel_cv=parallel_cv,
        dataset_workers_override=dataset_workers_override,
        cv_workers_override=cv_workers_override,
    )
    cpu_count = max(1, os.cpu_count() or 1)
    log.info(
        f'Parallel execution: cpu_count={cpu_count}, datasets={parallel_datasets} (workers={dataset_workers}), '
        f'cross_validation={parallel_cv} (workers={cv_workers})'
    )

    # --- Experiment 1: SVC with nested CV on all requested datasets ---
    svc_results_frames = []
    svc_history_frames = []

    def _run_svc_for_dataset(dataset_index: int, dataset_label: str, X: np.ndarray, y: np.ndarray):
        fold_seed = svc_seed + 100 * dataset_index
        log.info(
            f"Starting nested-CV benchmark: dataset={dataset_label} | model=SVC | methods={methods} | "
            f"outer_splits={svc_outer_splits} | n_iter={svc_n_iter} | seed={fold_seed}"
        )
        results, history = nested_cv_benchmark(
            X=X,
            y=y,
            estimator_builder=svc_builder,
            space=SVC_SPACE,
            methods=methods,
            outer_splits=svc_outer_splits,
            inner_splits=svc_inner_splits,
            n_iter=svc_n_iter,
            inner_repeats=svc_inner_repeats,
            seed=fold_seed,
            metric=svc_metric,
            label=dataset_label,
            output_dir=output_dir,
            cv_workers=cv_workers,
            smac_n_workers=smac_n_workers,
            smac_walltime_limit=smac_walltime_limit,
            smac_trial_walltime_limit=smac_trial_walltime_limit,
        )
        log.info(f"Nested-CV benchmark complete for {dataset_label}. Rows in results: {len(results)}")
        return dataset_label, results, history

    if dataset_workers > 1:
        with ThreadPoolExecutor(max_workers=dataset_workers) as executor:
            futures = [
                executor.submit(_run_svc_for_dataset, dataset_index, dataset_label, X, y)
                for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1)
            ]
            for future in as_completed(futures):
                dataset_label, results, history = future.result()
                svc_results_frames.append(results)
                svc_history_frames.append(history)
                _write_dataset_checkpoint(output_dir, 'svc_nested', dataset_label, results, history)
                _write_phase_checkpoint_snapshot(output_dir, 'svc_nested', svc_results_frames, svc_history_frames)
    else:
        for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1):
            _, results, history = _run_svc_for_dataset(dataset_index, dataset_label, X, y)
            svc_results_frames.append(results)
            svc_history_frames.append(history)
            _write_dataset_checkpoint(output_dir, 'svc_nested', dataset_label, results, history)
            _write_phase_checkpoint_snapshot(output_dir, 'svc_nested', svc_results_frames, svc_history_frames)

    svc_results_all = pd.concat(svc_results_frames, ignore_index=True)
    svc_history_all = pd.concat(svc_history_frames, ignore_index=True)

    svc_results_path = output_dir / 'svc_nested_results.csv'
    svc_history_path = output_dir / 'svc_nested_history.csv'
    svc_summary_path = output_dir / 'svc_nested_summary.csv'
    _write_csv_batch_atomic([
        (svc_results_all, svc_results_path),
        (svc_history_all, svc_history_path),
        (summarize_results(svc_results_all), svc_summary_path),
    ])
    log.info(f"SVC results written to {svc_results_path}")
    log.info(f"SVC history written to {svc_history_path}")
    log.info(f"SVC summary written to {svc_summary_path}")

    # --- Experiment 2: MLP with repeated holdout on all requested datasets ---
    mlp_results_frames = []
    mlp_history_frames = []

    def _run_mlp_for_dataset(dataset_index: int, dataset_label: str, X: np.ndarray, y: np.ndarray):
        rep_seed = mlp_seed + 100 * dataset_index
        log.info(
            f"Starting repeated-holdout benchmark: dataset={dataset_label} | model=MLP | methods={methods} | "
            f"n_repeats={mlp_n_repeats} | n_iter={mlp_n_iter} | seed={rep_seed}"
        )
        results2, history2 = repeated_holdout_benchmark(
            X=X,
            y=y,
            estimator_builder=mlp_builder,
            space=MLP_SPACE,
            methods=methods,
            n_repeats=mlp_n_repeats,
            test_size=mlp_test_size,
            inner_splits=mlp_inner_splits,
            n_iter=mlp_n_iter,
            inner_repeats=mlp_inner_repeats,
            seed=rep_seed,
            metric=mlp_metric,
            label=dataset_label,
            output_dir=output_dir,
            cv_workers=cv_workers,
            smac_n_workers=smac_n_workers,
            smac_walltime_limit=smac_walltime_limit,
            smac_trial_walltime_limit=smac_trial_walltime_limit,
        )
        log.info(f"Repeated-holdout benchmark complete for {dataset_label}. Rows in results: {len(results2)}")
        return dataset_label, results2, history2

    if dataset_workers > 1:
        with ThreadPoolExecutor(max_workers=dataset_workers) as executor:
            futures = [
                executor.submit(_run_mlp_for_dataset, dataset_index, dataset_label, X, y)
                for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1)
            ]
            for future in as_completed(futures):
                dataset_label, results2, history2 = future.result()
                mlp_results_frames.append(results2)
                mlp_history_frames.append(history2)
                _write_dataset_checkpoint(output_dir, 'mlp_holdout', dataset_label, results2, history2)
                _write_phase_checkpoint_snapshot(output_dir, 'mlp_holdout', mlp_results_frames, mlp_history_frames)
    else:
        for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1):
            _, results2, history2 = _run_mlp_for_dataset(dataset_index, dataset_label, X, y)
            mlp_results_frames.append(results2)
            mlp_history_frames.append(history2)
            _write_dataset_checkpoint(output_dir, 'mlp_holdout', dataset_label, results2, history2)
            _write_phase_checkpoint_snapshot(output_dir, 'mlp_holdout', mlp_results_frames, mlp_history_frames)

    mlp_results_all = pd.concat(mlp_results_frames, ignore_index=True)
    mlp_history_all = pd.concat(mlp_history_frames, ignore_index=True)

    mlp_results_path = output_dir / 'mlp_holdout_results.csv'
    mlp_history_path = output_dir / 'mlp_holdout_history.csv'
    mlp_summary_path = output_dir / 'mlp_holdout_summary.csv'
    _write_csv_batch_atomic([
        (mlp_results_all, mlp_results_path),
        (mlp_history_all, mlp_history_path),
        (summarize_results(mlp_results_all), mlp_summary_path),
    ])
    log.info(f"MLP results written to {mlp_results_path}")
    log.info(f"MLP history written to {mlp_history_path}")
    log.info(f"MLP summary written to {mlp_summary_path}")

    if plot_results and (len(methods) < 2 or len(loaded_datasets) < 2):
        log.info('Skipping comparison plots: they need at least two methods and two datasets.')
    elif plot_results:
        resolved_plot_metric = plot_metric
        if plot_metric == 'auto':
            metrics = {svc_metric, mlp_metric}
            resolved_plot_metric = 'test_balanced_accuracy' if metrics == {'balanced_accuracy'} else 'test_accuracy'
        plots_dir = generate_plots(
            results_dir=output_dir,
            output_dir=plot_output_dir,
            metric=resolved_plot_metric,
            history_metric=plot_history_metric,
            image_format=plot_format,
        )
        log.info(
            f"Plots written to {plots_dir.resolve()} | metric={resolved_plot_metric} | history_metric={plot_history_metric} | format={plot_format}"
        )

    if run_global_ablation:
        p0_values = sorted(set(ablation_global_p0 or [0.20, 0.35, 0.50, 0.65, 0.80]))
        invalid = [value for value in p0_values if not (0.0 < value < 1.0)]
        if invalid:
            raise ValueError(f'All --ablation-global-p0 values must be in (0, 1). Invalid: {invalid}')

        ablation_results_frames = []
        ablation_history_frames = []

        def _run_ablation_for_dataset(
            global_p0: float,
            dataset_index: int,
            dataset_label: str,
            X: np.ndarray,
            y: np.ndarray,
        ):
            run_seed = (svc_seed if ablation_model == 'svc' else mlp_seed) + 1000 * dataset_index + int(global_p0 * 100)
            if ablation_model == 'svc':
                results_ab, history_ab = nested_cv_benchmark(
                    X=X,
                    y=y,
                    estimator_builder=svc_builder,
                    space=SVC_SPACE,
                    methods=['adaptive_ashet'],
                    outer_splits=svc_outer_splits,
                    inner_splits=svc_inner_splits,
                    n_iter=svc_n_iter,
                    inner_repeats=svc_inner_repeats,
                    seed=run_seed,
                    metric=svc_metric,
                    label=dataset_label,
                    output_dir=output_dir,
                    adaptive_p0_global=global_p0,
                    cv_workers=cv_workers,
                    smac_walltime_limit=smac_walltime_limit,
                    smac_trial_walltime_limit=smac_trial_walltime_limit,
                )
            else:
                results_ab, history_ab = repeated_holdout_benchmark(
                    X=X,
                    y=y,
                    estimator_builder=mlp_builder,
                    space=MLP_SPACE,
                    methods=['adaptive_ashet'],
                    n_repeats=mlp_n_repeats,
                    test_size=mlp_test_size,
                    inner_splits=mlp_inner_splits,
                    n_iter=mlp_n_iter,
                    inner_repeats=mlp_inner_repeats,
                    seed=run_seed,
                    metric=mlp_metric,
                    label=dataset_label,
                    output_dir=output_dir,
                    adaptive_p0_global=global_p0,
                    cv_workers=cv_workers,
                    smac_walltime_limit=smac_walltime_limit,
                    smac_trial_walltime_limit=smac_trial_walltime_limit,
                )
            results_ab = results_ab.copy()
            history_ab = history_ab.copy()
            results_ab['ablation_global_p0'] = global_p0
            history_ab['ablation_global_p0'] = global_p0
            results_ab['ablation_model'] = ablation_model
            history_ab['ablation_model'] = ablation_model
            return dataset_label, global_p0, results_ab, history_ab

        for global_p0 in p0_values:
            log.info(
                f"Starting global-search ablation run: model={ablation_model} | p0_global={global_p0:.2f}"
            )
            if dataset_workers > 1:
                with ThreadPoolExecutor(max_workers=dataset_workers) as executor:
                    futures = [
                        executor.submit(_run_ablation_for_dataset, global_p0, dataset_index, dataset_label, X, y)
                        for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1)
                    ]
                    for future in as_completed(futures):
                        dataset_label, p0_value, results_ab, history_ab = future.result()
                        ablation_results_frames.append(results_ab)
                        ablation_history_frames.append(history_ab)
                        _write_dataset_checkpoint(
                            output_dir,
                            f'global_ablation_{ablation_model}',
                            f'{dataset_label}__p0_{p0_value:.2f}',
                            results_ab,
                            history_ab,
                        )
                        _write_phase_checkpoint_snapshot(
                            output_dir,
                            f'global_ablation_{ablation_model}',
                            ablation_results_frames,
                            ablation_history_frames,
                        )
            else:
                for dataset_index, (dataset_label, X, y) in enumerate(loaded_datasets, start=1):
                    _, p0_value, results_ab, history_ab = _run_ablation_for_dataset(global_p0, dataset_index, dataset_label, X, y)
                    ablation_results_frames.append(results_ab)
                    ablation_history_frames.append(history_ab)
                    _write_dataset_checkpoint(
                        output_dir,
                        f'global_ablation_{ablation_model}',
                        f'{dataset_label}__p0_{p0_value:.2f}',
                        results_ab,
                        history_ab,
                    )
                    _write_phase_checkpoint_snapshot(
                        output_dir,
                        f'global_ablation_{ablation_model}',
                        ablation_results_frames,
                        ablation_history_frames,
                    )

        if ablation_results_frames:
            ablation_results_all = pd.concat(ablation_results_frames, ignore_index=True)
            ablation_history_all = pd.concat(ablation_history_frames, ignore_index=True)
            ablation_results_path = output_dir / 'adaptive_global_p0_ablation_results.csv'
            ablation_history_path = output_dir / 'adaptive_global_p0_ablation_history.csv'
            _write_csv_batch_atomic([
                (ablation_results_all, ablation_results_path),
                (ablation_history_all, ablation_history_path),
                (summarize_results(ablation_results_all), output_dir / 'adaptive_global_p0_ablation_summary.csv'),
            ])
            log.info(f"Global-search ablation results written to {ablation_results_path}")
            log.info(f"Global-search ablation history written to {ablation_history_path}")

    log.info(f"All experiments done. Output directory: {output_dir.resolve()}")


if __name__ == '__main__':
    args = _parse_args()
    args.methods = _order_methods(args.methods)
    _ensure_optional_dependencies(args.methods)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = _resolve_log_file(args.output_dir, args.log_file)
    _setup_logging(args.log_level, log_file=log_file)
    manifest_path = _write_manifest(args.output_dir, args, log_file)
    log.info(f"Experiment preset: {args.preset}")
    log.info(f"Experiment methods (run order): {args.methods}")
    log.info(f"Experiment manifest written to {manifest_path}")
    log.info(f"Run started at local time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"Run log written to {log_file.resolve()}")
    main(
        datasets=args.datasets,
        methods=args.methods,
        output_dir=args.output_dir,
        svc_outer_splits=args.svc_outer_splits,
        svc_inner_splits=args.svc_inner_splits,
        svc_n_iter=args.svc_n_iter,
        svc_inner_repeats=args.svc_inner_repeats,
        svc_seed=args.svc_seed,
        svc_metric=args.svc_metric,
        mlp_n_repeats=args.mlp_n_repeats,
        mlp_test_size=args.mlp_test_size,
        mlp_inner_splits=args.mlp_inner_splits,
        mlp_n_iter=args.mlp_n_iter,
        mlp_inner_repeats=args.mlp_inner_repeats,
        mlp_seed=args.mlp_seed,
        mlp_metric=args.mlp_metric,
        plot_results=args.plot_results,
        plot_output_dir=args.plot_output_dir,
        plot_metric=args.plot_metric,
        plot_history_metric=args.plot_history_metric,
        plot_format=args.plot_format,
        run_global_ablation=args.run_global_ablation,
        ablation_global_p0=args.ablation_global_p0,
        ablation_model=args.ablation_model,
        parallel_datasets=args.parallel_datasets,
        parallel_cv=args.parallel_cv,
        dataset_workers_override=args.dataset_workers,
        cv_workers_override=args.cv_workers,
        smac_n_workers=args.smac_n_workers,
        smac_walltime_limit=args.smac_walltime_limit,
        smac_trial_walltime_limit=args.smac_trial_walltime_limit,
        csv_datasets=args.csv,
    )
