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

Suggested next extension points:
- Add adapters for SMAC3, BOHB, and DEHB if those packages are in your environment.
- Replace the example spaces with your paper's exact search spaces.
- Replace sklearn demo datasets with your UCI/OpenML/HPOBench/YAHPO pipelines.

