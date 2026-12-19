import json

import numpy as np
import pytest
from sklearn.datasets import make_classification

from simopt_hpo import SVC_SPACE, run_random_search, run_simopt_hpo, svc_builder


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=120, n_features=6, random_state=0)
    return X, y


def test_random_search_runs(data):
    X, y = data
    res = run_random_search(svc_builder, SVC_SPACE, X, y, n_iter=4, seed=0)
    assert len(res.history) == 4


def test_simopt_hpo_phases(data):
    X, y = data
    res = run_simopt_hpo(svc_builder, SVC_SPACE, X, y, n_iter=10, seed=5, race_frac=0.3)
    actions = res.history["action"].tolist()
    assert len(actions) == 10
    assert actions[-3:] == ["R", "R", "R"]
    assert set(actions[:7]) <= {"T", "G"}
    assert set(res.best_config) == set(SVC_SPACE.keys())
    assert 0.0 <= res.best_score <= 1.0


def test_simopt_hpo_race_replicates_only_finalists(data):
    # Every race step re-evaluates a configuration already in the archive, and the
    # returned configuration's score is its pooled mean over all its evaluations.
    X, y = data
    res = run_simopt_hpo(svc_builder, SVC_SPACE, X, y, n_iter=12, seed=1, race_frac=0.25, n_contenders=2)
    h = res.history
    searched = set(h.loc[h["action"] != "R", "config"])
    raced = h.loc[h["action"] == "R", "config"]
    assert set(raced) <= searched
    assert raced.nunique() <= 2 + 1  # the finalist set may change once a finalist drops
    best = json.dumps(res.best_config)
    assert res.best_score == pytest.approx(h.loc[h["config"] == best, "score_mean"].mean())


def test_simopt_hpo_is_deterministic_given_seed(data):
    X, y = data
    a = run_simopt_hpo(svc_builder, SVC_SPACE, X, y, n_iter=8, seed=7)
    b = run_simopt_hpo(svc_builder, SVC_SPACE, X, y, n_iter=8, seed=7)
    assert a.best_config == b.best_config
    assert np.allclose(a.history["score_mean"], b.history["score_mean"])
