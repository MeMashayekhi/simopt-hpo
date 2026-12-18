import numpy as np
import pytest
from sklearn.datasets import make_classification

from simopt_hpo import SVC_SPACE, run_adaptive_ashet, run_random_search, svc_builder


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=120, n_features=6, random_state=0)
    return X, y


@pytest.mark.parametrize("schedule", ["constant", "log"])
def test_adaptive_ashet_runs_and_respects_floor(data, schedule):
    X, y = data
    res = run_adaptive_ashet(
        svc_builder, SVC_SPACE, X, y, n_iter=12, inner_splits=3, seed=1,
        floor_schedule=schedule, burn_in=3,
    )
    assert set(res.best_config) == set(SVC_SPACE.keys())
    assert 0.0 <= res.best_score <= 1.0
    probs = res.history[["pG", "pL", "pR", "pC"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs.min() > 0.0
    if schedule == "log":
        t = np.arange(1, len(probs) + 1)
        eps = np.minimum(0.2, 0.1 / np.log(t + 2))
        assert (probs.min(axis=1) >= eps - 1e-12).all()


def test_bad_schedule_rejected(data):
    X, y = data
    with pytest.raises(ValueError):
        run_adaptive_ashet(svc_builder, SVC_SPACE, X, y, n_iter=2, floor_schedule="nope")


def test_random_search_runs(data):
    X, y = data
    res = run_random_search(svc_builder, SVC_SPACE, X, y, n_iter=4, seed=0)
    assert len(res.history) == 4


def test_ashet_v2_runs_and_respects_floor(data):
    from simopt_hpo import run_ashet_v2

    X, y = data
    res = run_ashet_v2(svc_builder, SVC_SPACE, X, y, n_iter=20, inner_splits=3, seed=2)
    assert set(res.best_config) == set(SVC_SPACE.keys())
    probs = res.history[["pG", "pL", "pR", "pC"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs.min() >= 0.05 / (1 + 4 * 0.05) - 1e-12
    assert set(res.history["action"]) <= {"G", "L", "R", "C"}


@pytest.mark.parametrize("proposal,crn", [("tpe", False), ("uniform", True), ("tpe", True)])
def test_ashet_tpe_and_crn_options(data, proposal, crn):
    pytest.importorskip("optuna")
    X, y = data
    res = run_adaptive_ashet(
        svc_builder, SVC_SPACE, X, y, n_iter=16, inner_splits=3, seed=3,
        burn_in=3, global_proposal=proposal, crn=crn,
    )
    assert set(res.best_config) == set(SVC_SPACE.keys())
    assert 0.0 <= res.best_score <= 1.0
    assert set(res.history["action"]) <= {"G", "L", "R", "C"}


def test_crn_scores_first_evaluations_on_shared_splits(data):
    # With CRN the first evaluation of a configuration does not depend on when it happens.
    from simopt_hpo.optimizers import crossval_score

    X, y = data
    res = run_adaptive_ashet(svc_builder, SVC_SPACE, X, y, n_iter=8, seed=4, burn_in=8, crn=True)
    first = res.history.iloc[-1]
    import json
    again, _, _ = crossval_score(svc_builder, json.loads(first["config"]), X, y, 3, 1, 4 + 2000, "accuracy")
    assert again == pytest.approx(first["score_mean"])


def test_bad_global_proposal_rejected(data):
    X, y = data
    with pytest.raises(ValueError):
        run_adaptive_ashet(svc_builder, SVC_SPACE, X, y, n_iter=2, global_proposal="nope")


def test_ashet_race_phases(data):
    pytest.importorskip("optuna")
    from simopt_hpo.optimizers import run_ashet_race

    X, y = data
    res = run_ashet_race(svc_builder, SVC_SPACE, X, y, n_iter=10, seed=5, race_frac=0.3)
    actions = res.history["action"].tolist()
    assert actions[-3:] == ["R", "R", "R"]
    assert set(actions[:7]) <= {"T", "G"}
    assert 0.0 <= res.best_score <= 1.0
