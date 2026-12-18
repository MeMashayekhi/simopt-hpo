# Benchmark scripts (not part of the installed package)

These scripts reproduce the paper experiments. Datasets are downloaded from OpenML at run time and are never redistributed with `simopt-hpo`. Run them from a source checkout.

This script provides a working experiment harness for the revised paper.

Included:
- Adaptive ASHET with four actions: global, local, refine, and choice search.
- Nested cross-validation for small/medium tabular tasks.
- Repeated stratified holdout for heavier models.
- Built-in examples for SVC and MLPClassifier.
- Baselines: Random Search, Optuna TPE, SMAC3, BOHB, and DEHB.
- Automated loading of all 12 tabular datasets listed in the manuscript methodology.

Main functions:
- `nested_cv_benchmark(...)`
- `repeated_holdout_benchmark(...)`
- `run_adaptive_ashet(...)`
- `run_random_search(...)`
- `run_optuna_tpe(...)`
- `run_smac3(...)`
- `run_bohb(...)`
- `run_dehb(...)`

How to run the example:
- Install dependencies from the repository root:

```bash
uv sync --extra benchmarks
```

- Run the default example benchmark:

```bash
uv run python benchmarks/run_experiment_example.py
```

This default run now uses the `comprehensive` preset, evaluates all 12 datasets, and generates plots automatically.

- Run the more thorough comparison with all methods:

```bash
uv run python benchmarks/run_experiment_example.py --preset comprehensive
```

- Write outputs to a custom directory if you do not want to use the default output path:

Use a real writable directory here, not the literal placeholder text. From the repo root, `./output` is a safe example:

```bash
uv run python benchmarks/run_experiment_example.py \
	--output-dir ./output
```

- Generate plots in the same run:

```bash
uv run python benchmarks/run_experiment_example.py \
	--preset comprehensive \
	--plot-results
```

- Skip automatic plot generation if you only want the CSV outputs:

```bash
uv run python benchmarks/run_experiment_example.py --no-plot-results
```

- Or generate plots later from the saved CSV files:

```bash
poetry run uv run python benchmarks/plot_results.py --results-dir ./output
```

What gets written to the output directory:
- `*_results.csv`: per-fold or per-repeat benchmark results.
- `*_history.csv`: per-iteration search traces for each method.
- `*_summary.csv`: aggregated mean and standard deviation summaries.
- `adaptive_global_p0_ablation_results.csv`: adaptive-ASHET ablation sweep results over initial global-search probability.
- `adaptive_global_p0_ablation_history.csv`: per-iteration traces for the ablation sweep.
- `experiment.log`: run log with methods and benchmark settings.
- `experiment_manifest.json`: machine-readable run configuration.
- `plots/`: generated figures when plotting is enabled.

Experiment presets and logging:
- The example runner supports `--preset standard` and `--preset comprehensive`.
- `standard` keeps the smaller demo budget.
- `comprehensive` expands the search budget and uses all available methods by default.
- `dehb` support is implemented in the runner, but DEHB is not part of the `benchmarks` extra because of upstream NumPy compatibility constraints.
- To use `dehb`, install it manually (`uv pip install dehb`) in a compatible environment, then include `--methods ... dehb`.
- The bare `uv run python benchmarks/run_experiment_example.py` command now defaults to `comprehensive` and writes plots unless you pass `--no-plot-results`.
- Each run now writes `experiment.log` and `experiment_manifest.json` into the output directory so the exact methods and parameters are stored with the CSV outputs.
- You can choose datasets with `--datasets`; the default is the full 12-dataset set:
	`balance_scale banknote_authentication blood_transfusion climate contraceptive_method electricity_grid_stability letter_recognition magic_gamma_telescope seeds spambase wall_following_robot wholesale_customers`.

Example comprehensive run:

```bash
uv run python benchmarks/run_experiment_example.py --preset comprehensive
```

To generate plots automatically at the end of the run:

```bash
uv run python benchmarks/run_experiment_example.py --preset comprehensive --plot-results
```

To disable plotting for a specific run:

```bash
uv run python benchmarks/run_experiment_example.py --no-plot-results
```

You can still override any individual parameter on top of the preset, for example:

```bash
uv run python benchmarks/run_experiment_example.py \
	--preset comprehensive \
	--plot-results \
	--svc-n-iter 150 \
	--mlp-n-iter 100
```

Useful plotting flags on the runner:
- `--plot-results`
- `--plot-output-dir ./plots`
- `--plot-metric auto`, `test_accuracy`, or `test_balanced_accuracy`
- `--plot-history-metric best_so_far` or `score_mean`
- `--plot-format png`
- `--run-global-ablation` / `--no-run-global-ablation`
- `--ablation-global-p0 0.20 0.35 0.50 0.65 0.80`
- `--ablation-model svc` or `mlp`

Plotting experiment results:
- Run the example benchmark first so the CSV files are written.
- If you used the example script's default output directory, you can generate plots directly with:

```bash
uv run python benchmarks/plot_results.py
```

- Or point explicitly to a results directory with:

```bash
uv run python benchmarks/plot_results.py \
	--results-dir /home/mehdi/OneDrive/Documents/ASHET/output \
	--output-dir /home/mehdi/OneDrive/Documents/ASHET/output/plots
```

This creates:
- `metric_by_dataset.png`: distribution of the chosen test metric for each method on each dataset.
- `metric_heatmap.png`: mean metric value for each dataset/method pair.
- `convergence_by_dataset.png`: average search progress across iterations for each dataset.
- `friedman_<metric>.csv`: Friedman omnibus test summary across datasets.
- `nemenyi_posthoc_<metric>.csv`: Nemenyi pairwise post-hoc comparisons.
- `critical_difference_<metric>.png`: critical difference diagram for average method ranks.
- `global_search_ablation_convergence.png` and `global_search_ablation_final_<metric>.png`: ablation figures when ablation CSVs are present.

Useful flags:
- `--metric test_accuracy` or `--metric test_balanced_accuracy`
- `--history-metric best_so_far` or `--history-metric score_mean`
- `--format png` to change the output file extension if needed
- `--alpha 0.05` for Friedman/Nemenyi significance level

Suggested next extension points:
- Replace the current OpenML-only dataset loading with a local cached copy for fully offline reproducibility.
- Replace the example spaces with your paper's exact search spaces.
- Add HPOBench and YAHPO Gym benchmark drivers for the manuscript's benchmark section.


## Manuscript figures and tables

After a benchmark run, build the manuscript assets (critical-difference diagrams, anytime rank, convergence, action probabilities, p0 ablation, result tables) from the CSVs in `output/`:

```bash
uv run python benchmarks/run_model_benchmark.py
```

They are written to `output/manuscript/{figures,tables}` (git-ignored). Use `--results-dir` and `--output-dir` to override.

## ASHET-TC and the nine-task suite

`run_task_benchmark.py` compares ASHET variants with baselines on nine offline scikit-learn tasks (three classification, three regression, three multilabel; nothing is downloaded). The suite is the `DATASETS` table at the top of the script, so it is easy to edit.

ASHET variants (all are `run_adaptive_ashet` with different options):

- `adaptive_ashet`: the original method.
- `ashet_tpe_crn` (ASHET-TC): the global action asks Optuna's TPE for a configuration (with probability 0.8, otherwise a uniform draw), and new configurations are first evaluated on one shared CV partition (common random numbers). Refinement still uses fresh partitions.
- `ashet_tpe`, `ashet_crn`: each change on its own, as ablations.

```bash
uv run python benchmarks/run_task_benchmark.py                      # SVM, 40 evaluations, seed 7
uv run python benchmarks/run_task_benchmark.py --seeds 7 8 9 --n-iter 60
uv run python benchmarks/run_task_benchmark.py --model mlp --datasets diabetes friedman1
uv run python benchmarks/run_task_benchmark.py --summary-only       # rebuild summary.txt only
```

Results go to `output/task_benchmark/` (`results.csv`, `history.csv`, `summary.txt`). Interrupted runs resume from the per-job checkpoints in the same folder.
