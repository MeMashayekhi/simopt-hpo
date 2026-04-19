# HPO validation suite

This script provides a working experiment harness for the revised paper.

Included:
- Adaptive R-BEESE-C with four actions: global, local, refine, and choice search.
- Nested cross-validation for small/medium tabular tasks.
- Repeated stratified holdout for heavier models.
- Built-in examples for SVC and MLPClassifier.
- Optional Optuna TPE baseline if `optuna` is installed.

Main functions:
- `nested_cv_benchmark(...)`
- `repeated_holdout_benchmark(...)`
- `run_adaptive_rbeesec(...)`
- `run_random_search(...)`
- `run_optuna_tpe(...)`

How to run the example:
- Install dependencies from the repository root:

```bash
poetry install
```

- Run the default example benchmark:

```bash
poetry run python -m rbeesec.run_experiment_example
```

This default run now uses the `comprehensive` preset and generates plots automatically.

- Run the more thorough comparison with all three methods:

```bash
poetry run python -m rbeesec.run_experiment_example --preset comprehensive
```

- Write outputs to a custom directory if you do not want to use the default output path:

Use a real writable directory here, not the literal placeholder text. From the repo root, `./output` is a safe example:

```bash
poetry run python -m rbeesec.run_experiment_example \
	--output-dir ./output
```

- Generate plots in the same run:

```bash
poetry run python -m rbeesec.run_experiment_example \
	--preset comprehensive \
	--plot-results
```

- Skip automatic plot generation if you only want the CSV outputs:

```bash
poetry run python -m rbeesec.run_experiment_example --no-plot-results
```

- Or generate plots later from the saved CSV files:

```bash
poetry run python -m rbeesec.plot_results --results-dir ./output
```

What gets written to the output directory:
- `*_results.csv`: per-fold or per-repeat benchmark results.
- `*_history.csv`: per-iteration search traces for each method.
- `*_summary.csv`: aggregated mean and standard deviation summaries.
- `experiment.log`: run log with methods and benchmark settings.
- `experiment_manifest.json`: machine-readable run configuration.
- `plots/`: generated figures when plotting is enabled.

Experiment presets and logging:
- The example runner supports `--preset standard` and `--preset comprehensive`.
- `standard` keeps the smaller demo budget.
- `comprehensive` expands the search budget and uses all three methods: `adaptive_rbeesec`, `random_search`, and `optuna_tpe`.
- The bare `python -m rbeesec.run_experiment_example` command now defaults to `comprehensive` and writes plots unless you pass `--no-plot-results`.
- Each run now writes `experiment.log` and `experiment_manifest.json` into the output directory so the exact methods and parameters are stored with the CSV outputs.

Example comprehensive run:

```bash
python -m rbeesec.run_experiment_example --preset comprehensive
```

To generate plots automatically at the end of the run:

```bash
python -m rbeesec.run_experiment_example --preset comprehensive --plot-results
```

To disable plotting for a specific run:

```bash
python -m rbeesec.run_experiment_example --no-plot-results
```

You can still override any individual parameter on top of the preset, for example:

```bash
python -m rbeesec.run_experiment_example \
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

Plotting experiment results:
- Run the example benchmark first so the CSV files are written.
- If you used the example script's default output directory, you can generate plots directly with:

```bash
python -m rbeesec.plot_results
```

- Or point explicitly to a results directory with:

```bash
python -m rbeesec.plot_results \
	--results-dir /home/mehdi/OneDrive/Documents/RBEESEC/output \
	--output-dir /home/mehdi/OneDrive/Documents/RBEESEC/output/plots
```

This creates:
- `metric_by_dataset.png`: distribution of the chosen test metric for each method on each dataset.
- `metric_heatmap.png`: mean metric value for each dataset/method pair.
- `convergence_by_dataset.png`: average search progress across iterations for each dataset.

Useful flags:
- `--metric test_accuracy` or `--metric test_balanced_accuracy`
- `--history-metric best_so_far` or `--history-metric score_mean`
- `--format png` to change the output file extension if needed

Suggested next extension points:
- Add adapters for SMAC3, BOHB, and DEHB if those packages are in your environment.
- Replace the example spaces with your paper's exact search spaces.
- Replace sklearn demo datasets with your UCI/OpenML/HPOBench/YAHPO pipelines.

