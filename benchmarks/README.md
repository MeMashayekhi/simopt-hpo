# Benchmark scripts (not part of the installed package)

These scripts reproduce the paper's experiments. Run them from a source checkout after
installing the benchmark dependencies:

```bash
uv sync --extra benchmarks
```

Datasets are downloaded from OpenML at run time and are never redistributed with
`simopt-hpo`. Every script writes to a folder under `output/` (git-ignored), and
interrupted runs resume from per-job checkpoints in that folder.

## Held-out suite (the paper's main comparison)

`run_suite_benchmark.py` compares SimOpt-HPO with random search, Optuna TPE, SMAC3 and BOHB on
23 datasets: 12 from OpenML-CC18, 8 from OpenML-CTR23, and the multilabel datasets yeast,
scene and emotions. SVMs use nested cross-validation (5 outer folds, 60 evaluations); MLPs
use 5 repeated 80/20 holdouts (50 evaluations). Each evaluation is 2 repeats of 3-fold
cross-validation. All methods in a job share the outer splits, so comparisons are paired.

```bash
uv run python benchmarks/run_suite_benchmark.py                           # full study
uv run python benchmarks/run_suite_benchmark.py --models svm --datasets car churn
uv run python benchmarks/run_suite_benchmark.py --n-iter-scale 0.2        # quick check
uv run python benchmarks/run_suite_benchmark.py --summary-only            # rebuild summary.txt
```

Outputs in `output/suite/`: `results.csv` (one row per dataset, model, outer split and
method), `history.csv` (one row per inner evaluation) and `summary.txt`.

## Paper figures, tables and statistics

```bash
uv run python benchmarks/make_manuscript_assets.py
```

reads `output/suite/` and writes the critical-difference diagrams, anytime-rank and
convergence figures, the result tables and `stats.json` (every number quoted in the
Results section) to `output/suite/manuscript/`. It also reads results produced by v0.1.0,
where SimOpt-HPO was named `ashet_race`.

## Development suite

`run_task_benchmark.py` compares SimOpt-HPO with random search and TPE on nine offline
scikit-learn tasks (three classification, three regression, three multilabel; nothing is
downloaded). SimOpt-HPO was designed on this suite. The development-stage variants it was
compared with there are in simopt-hpo v0.1.0.

```bash
uv run python benchmarks/run_task_benchmark.py                      # SVM, 40 evaluations, seed 7
uv run python benchmarks/run_task_benchmark.py --seeds 7 8 9 --n-iter 60
uv run python benchmarks/run_task_benchmark.py --model mlp --datasets diabetes friedman1
uv run python benchmarks/run_task_benchmark.py --summary-only
```

Outputs in `output/task_benchmark/`: `results.csv`, `history.csv`, `summary.txt`.

## General-purpose runner

`run_experiment_example.py` is a configurable harness for other comparisons (12 OpenML
classification datasets, offline example inputs, or your own CSV with
`--csv PATH TARGET_COLUMN`). Presets: `examples` (offline, small budget), `standard`,
`comprehensive_fast` and `comprehensive` (default).

```bash
uv run python benchmarks/run_experiment_example.py --preset examples --output-dir ./output/examples
uv run python benchmarks/run_experiment_example.py --methods simopt_hpo optuna_tpe --no-plot-results
```

It writes `*_results.csv`, `*_history.csv`, `*_summary.csv`, `experiment.log`,
`experiment_manifest.json` and, unless `--no-plot-results` is given, figures in `plots/`.
`plot_results.py --results-dir DIR` rebuilds the figures from saved CSVs.

DEHB is implemented but not part of the `benchmarks` extra because of upstream NumPy
compatibility constraints; install it with `uv pip install dehb` in a compatible
environment and pass `--methods ... dehb`.
