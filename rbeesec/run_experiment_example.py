
import argparse
import logging
import sys
from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_wine
from .config import MLP_SPACE, SVC_SPACE
from .hpo_validation_suite import (
    nested_cv_benchmark,
    repeated_holdout_benchmark,
    summarize_results,
    svc_builder,
    mlp_builder,
)

log = logging.getLogger(__name__)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        format='%(asctime)s  %(levelname)-8s  %(name)s  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run HPO comparison experiments (rbeesec vs baselines).',
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        default=['adaptive_rbeesec', 'random_search'],
        choices=['adaptive_rbeesec', 'random_search', 'optuna_tpe'],
        help='HPO methods to compare (default: adaptive_rbeesec random_search)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/home/mehdi/OneDrive/Documents/RBEESEC/output'),
        help='Directory where CSV result files are written (default: current directory)',
    )
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], help='Logging verbosity (default: INFO)')

    # SVC / nested-CV arguments
    svc = parser.add_argument_group('SVC nested-CV experiment')
    svc.add_argument('--svc-outer-splits', type=int, default=5, help='Outer CV folds (default: 5)')
    svc.add_argument('--svc-inner-splits', type=int, default=3, help='Inner CV folds (default: 3)')
    svc.add_argument('--svc-n-iter', type=int, default=30, help='HPO iterations for SVC (default: 30)')
    svc.add_argument('--svc-inner-repeats', type=int, default=1, help='Inner CV repeats (default: 1)')
    svc.add_argument('--svc-seed', type=int, default=42, help='Random seed for SVC experiment (default: 42)')
    svc.add_argument('--svc-metric', default='accuracy', choices=['accuracy', 'balanced_accuracy'], help='Scoring metric for SVC (default: accuracy)')

    # MLP / repeated-holdout arguments
    mlp = parser.add_argument_group('MLP repeated-holdout experiment')
    mlp.add_argument('--mlp-n-repeats', type=int, default=5, help='Number of holdout repeats (default: 5)')
    mlp.add_argument('--mlp-test-size', type=float, default=0.2, help='Holdout test fraction (default: 0.2)')
    mlp.add_argument('--mlp-inner-splits', type=int, default=3, help='Inner CV folds (default: 3)')
    mlp.add_argument('--mlp-n-iter', type=int, default=20, help='HPO iterations for MLP (default: 20)')
    mlp.add_argument('--mlp-inner-repeats', type=int, default=1, help='Inner CV repeats (default: 1)')
    mlp.add_argument('--mlp-seed', type=int, default=123, help='Random seed for MLP experiment (default: 123)')
    mlp.add_argument('--mlp-metric', default='accuracy', choices=['accuracy', 'balanced_accuracy'], help='Scoring metric for MLP (default: accuracy)')

    return parser.parse_args()


def main(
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
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Experiment 1: SVC with nested CV on breast cancer ---
    log.info(f"Loading breast_cancer dataset")
    X, y = load_breast_cancer(return_X_y=True)
    log.info(f"Starting nested-CV benchmark: SVC | methods={methods} | outer_splits={svc_outer_splits} | n_iter={svc_n_iter} | seed={svc_seed}")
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
        seed=svc_seed,
        metric=svc_metric,
        label='breast_cancer_svc',
    )
    log.info(f"Nested-CV benchmark complete. Rows in results: {len(results)}")

    svc_results_path = output_dir / 'svc_nested_results.csv'
    svc_history_path = output_dir / 'svc_nested_history.csv'
    svc_summary_path = output_dir / 'svc_nested_summary.csv'
    results.to_csv(svc_results_path, index=False)
    history.to_csv(svc_history_path, index=False)
    summarize_results(results).to_csv(svc_summary_path, index=False)
    log.info(f"SVC results written to {svc_results_path}")
    log.info(f"SVC history written to {svc_history_path}")
    log.info(f"SVC summary written to {svc_summary_path}")

    # --- Experiment 2: MLP with repeated holdout on wine ---
    log.info(f"Loading wine dataset")
    X2, y2 = load_wine(return_X_y=True)
    log.info(f"Starting repeated-holdout benchmark: MLP | methods={methods} | n_repeats={mlp_n_repeats} | n_iter={mlp_n_iter} | seed={mlp_seed}")
    results2, history2 = repeated_holdout_benchmark(
        X=X2,
        y=y2,
        estimator_builder=mlp_builder,
        space=MLP_SPACE,
        methods=methods,
        n_repeats=mlp_n_repeats,
        test_size=mlp_test_size,
        inner_splits=mlp_inner_splits,
        n_iter=mlp_n_iter,
        inner_repeats=mlp_inner_repeats,
        seed=mlp_seed,
        metric=mlp_metric,
        label='wine_mlp',
    )
    log.info(f"Repeated-holdout benchmark complete. Rows in results: {len(results2)}")

    mlp_results_path = output_dir / 'mlp_holdout_results.csv'
    mlp_history_path = output_dir / 'mlp_holdout_history.csv'
    mlp_summary_path = output_dir / 'mlp_holdout_summary.csv'
    results2.to_csv(mlp_results_path, index=False)
    history2.to_csv(mlp_history_path, index=False)
    summarize_results(results2).to_csv(mlp_summary_path, index=False)
    log.info(f"MLP results written to {mlp_results_path}")
    log.info(f"MLP history written to {mlp_history_path}")
    log.info(f"MLP summary written to {mlp_summary_path}")

    log.info(f"All experiments done. Output directory: {output_dir.resolve()}")


if __name__ == '__main__':
    args = _parse_args()
    _setup_logging(args.log_level)
    main(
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
    )
