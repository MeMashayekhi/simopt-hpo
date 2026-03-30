
from sklearn.datasets import load_breast_cancer, load_wine
from hpo_validation_suite import (
    nested_cv_benchmark,
    repeated_holdout_benchmark,
    summarize_results,
    svc_builder,
    mlp_builder,
    SVC_SPACE,
    MLP_SPACE,
)

# Example 1: SVC with nested CV on breast cancer
X, y = load_breast_cancer(return_X_y=True)
methods = ['adaptive_rbeesec', 'random_search']
results, history = nested_cv_benchmark(
    X=X,
    y=y,
    estimator_builder=svc_builder,
    space=SVC_SPACE,
    methods=methods,
    outer_splits=5,
    inner_splits=3,
    n_iter=30,
    inner_repeats=1,
    seed=42,
    metric='accuracy',
    label='breast_cancer_svc',
)
results.to_csv('svc_nested_results.csv', index=False)
history.to_csv('svc_nested_history.csv', index=False)
summarize_results(results).to_csv('svc_nested_summary.csv', index=False)

# Example 2: MLP with repeated holdout on wine
X2, y2 = load_wine(return_X_y=True)
results2, history2 = repeated_holdout_benchmark(
    X=X2,
    y=y2,
    estimator_builder=mlp_builder,
    space=MLP_SPACE,
    methods=methods,
    n_repeats=5,
    test_size=0.2,
    inner_splits=3,
    n_iter=20,
    inner_repeats=1,
    seed=123,
    metric='accuracy',
    label='wine_mlp',
)
results2.to_csv('mlp_holdout_results.csv', index=False)
history2.to_csv('mlp_holdout_history.csv', index=False)
summarize_results(results2).to_csv('mlp_holdout_summary.csv', index=False)

print('Done. Files written:')
print('- svc_nested_results.csv')
print('- svc_nested_history.csv')
print('- svc_nested_summary.csv')
print('- mlp_holdout_results.csv')
print('- mlp_holdout_history.csv')
print('- mlp_holdout_summary.csv')
