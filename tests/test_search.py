import json

import numpy as np
import pytest
from sklearn.datasets import make_classification

from simopt_hpo import (
    SVC_SPACE,
    CategoricalParam,
    FloatParam,
    SearchSpace,
    run_random_search,
    run_simopt_hpo,
    svc_builder,
)
from simopt_hpo.optimizers import run_dehb, sample_from_spec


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


@pytest.mark.parametrize("choices", [
    [(50,), (50, 50)],
    [(50, 50), (20, 20)],
    ["scale", 0.1],
    [None, "balanced"],
    [True, False],
])
def test_categorical_choices_keep_their_values(data, choices):
    X, y = data
    rng = np.random.default_rng(0)
    drawn = [sample_from_spec(CategoricalParam(choices), rng) for _ in range(50)]
    assert {(type(v), v) for v in drawn} == {(type(c), c) for c in choices}

    # Uniform draws are also handed to TPE, which rejects values outside the choices.
    space = SearchSpace({"option": CategoricalParam(choices), "C": FloatParam(0.1, 10.0)})
    res = run_simopt_hpo(
        lambda cfg, seed: svc_builder({"C": cfg["C"], "gamma": 0.1, "kernel": "rbf"}, seed),
        space, X, y, n_iter=8, seed=0, uniform_global_prob=0.5,
    )
    assert "G" in set(res.history["action"])
    assert res.best_config["option"] in choices


def test_categorical_draws_match_v0_1_0():
    # v0.1.0 used the second of two rng.choice draws; the published benchmark depends on it.
    choices = SVC_SPACE["kernel"].choices
    old, new = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(100):
        old.choice(choices)
        assert sample_from_spec(SVC_SPACE["kernel"], new) == old.choice(choices)
        assert new.random() == old.random()


def test_dehb_runs(data):
    pytest.importorskip("dehb")
    X, y = data
    res = run_dehb(svc_builder, SVC_SPACE, X, y, n_iter=4, seed=0)
    assert len(res.history) == 4
    assert set(res.best_config) == set(SVC_SPACE.keys())
