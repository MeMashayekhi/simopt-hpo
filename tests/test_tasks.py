import copy

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_multilabel_classification, make_regression

from simopt_hpo import TASK_METRIC, make_builder, score_predictions, search_space_for
from simopt_hpo.optimizers import nested_cv_benchmark, run_simopt_hpo


def _data(task):
    if task == 'classification':
        return make_classification(n_samples=150, n_features=6, n_informative=4, n_classes=3, random_state=0)
    if task == 'regression':
        return make_regression(n_samples=150, n_features=6, noise=5.0, random_state=0)
    if task == 'multitarget_regression':
        return make_regression(n_samples=150, n_features=6, n_targets=3, noise=5.0, random_state=0)
    X, Y = make_multilabel_classification(n_samples=150, n_features=6, n_classes=3, random_state=0)
    return X, Y


@pytest.mark.parametrize('model', ['svm', 'mlp', 'gbm'])
@pytest.mark.parametrize('task', list(TASK_METRIC))
def test_every_model_task_pair_runs(model, task):
    X, y = _data(task)
    space = copy.deepcopy(search_space_for(model, task))
    if model == 'gbm':  # keep the test fast
        space.params['max_iter'] = type(space.params['max_iter'])(low=10, high=20)
    res, hist = nested_cv_benchmark(
        X, y, make_builder(model, task), space, methods=['simopt_hpo', 'random_search'],
        outer_splits=2, inner_splits=2, n_iter=7, seed=0, metric=TASK_METRIC[task],
    )
    assert len(res) == 4
    assert res['test_score'].between(0.0, 1.0).all()
    assert ('test_balanced_accuracy' in res) == (task == 'classification')


def test_r2_is_clipped_per_target():
    y = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    pred = np.array([[0.0, 10.0], [1.0, -10.0], [2.0, 10.0]])
    assert score_predictions('r2', y, pred) == pytest.approx(0.5)


def test_multilabel_balanced_accuracy():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    assert score_predictions('multilabel_balanced_accuracy', y, y) == 1.0


def test_simopt_hpo_regression_direct():
    X, y = _data('regression')
    res = run_simopt_hpo(make_builder('svm', 'regression'), search_space_for('svm', 'regression'),
                         X, y, n_iter=10, seed=0, metric='r2')
    assert 0.0 <= res.best_score <= 1.0
