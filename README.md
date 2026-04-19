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

