"""CPU tests on synthetic data. Run via reproduce.sh to set the import paths."""

import numpy as np
import pytest
from iou_cv import SpatialQualityGP, expand, partition
from review_policy import DEFAULT, IOU, Policy, order_by_policy
from study import W, choose
from tune_gp import MODES, config, shared_means


@pytest.mark.parametrize("mode", MODES)
def test_shared_grid(mode):
    spec = "A S L NF"
    rng = np.random.default_rng(127)
    x = rng.normal(size=(60, len(expand(spec))))
    x[:, 0] = 0.0
    y = rng.random((40, 4))
    y[:, 3] = 0.0

    def gp(nv, tc):
        return SpatialQualityGP(**config(spec, mode, 3.0, nv, tc)).fit(x[:40], y)

    params = [(0.001, 0.95), (0.2, 0), (0.02, 0.5)]
    pred = shared_means(gp(0.02, 0.5), y, x[40:], params)
    for z, pair in zip(pred, params):
        np.testing.assert_allclose(z, gp(*pair).predict_mean(x[40:]), atol=2e-11, rtol=0)


def test_policy_exact_and_immutable():
    rng = np.random.default_rng(794)
    mu = rng.random((80, 4))
    mu[0, 0] = 0.5
    mu[3, 0] = 1.02
    mu[5, 0] = -0.01
    mu[16:24] = mu[0]
    ids = rng.permutation(80).astype(str)
    group = np.arange(80) % 4
    d = dict(group=group, mean=mu, cov=np.tile(np.eye(4), (80, 1, 1)), tie=ids.argsort().argsort())
    orig = mu.copy()
    ref = dict(mean=mu[:17], cov=d["cov"][:17])
    order = choose(
        ids, mu[:, 0].clip(0, 1), mu[:, 1:], np.sort(ref["mean"][:, 1:] @ W), group, len(ids)
    )[0]
    np.testing.assert_array_equal(order, order_by_policy(d, ref, DEFAULT))
    np.testing.assert_array_equal(np.lexsort((ids, mu[:, 0].clip(0, 1))), order_by_policy(d, ref, IOU))
    for p in (Policy(center=0.0, gap=0.0), Policy(bonus=1.0, lower=1.0), Policy(mode="spatial")):
        np.testing.assert_array_equal(np.sort(order_by_policy(d, ref, p)), np.arange(len(ids)))
    np.testing.assert_array_equal(mu, orig)


def test_road_join():
    d = dict(
        road=np.array(["A2256W000757", "A2256W001212", "third", "fourth", "fourth"]),
        session=np.array([0, 0, 1, 2, 2]),
    )
    for t, h in partition(d, "road"):
        assert set(d["session"][t]).isdisjoint(d["session"][h])


def test_session_quota_including_partial_copies():
    from paired_sessions import yield_at_budget
    from review_policy import BUDGETS

    rng = np.random.default_rng(8216)
    weights = rng.integers(0, 5, (17, 90))
    # Exercise the slow path where the first one third has no resampled units.
    weights[0, :75] = 0
    critical = rng.random(90) < 0.28
    order = np.arange(90)
    approx = yield_at_budget(weights, order, critical)
    for i, w in enumerate(weights):
        c = np.repeat(critical, w)
        for j, pct in enumerate(BUDGETS):
            q = len(c) * pct / 100
            rem = q - int(q)
            count = c[: int(q)].sum() + rem * c[int(q)]
            assert approx[i, j] == pytest.approx(count * len(w) / len(c))


def test_nan_iou_keeps_review_slot_and_critical():
    from evaluate_locked import metrics

    y = np.zeros((5, 4))
    y[:, 0] = [np.nan, 0.2, 0.6, 0.5, 0.9]
    crit = np.array([True, False, False, False, False])
    d = dict(y=y, critical=crit, near_fn=crit, near_fp=~crit, off_fp=crit, far_error=crit)
    o = dict(
        mu=np.nan_to_num(y[:, 0]),
        sd=np.ones(5),
        width=np.ones(5),
        spatial=y[:, 1:],
        pos=np.arange(5),
        size=np.full(5, 5),
    )
    out = metrics(d, o, np.ones(5, bool), 20)
    assert out["defined"] == 4 and out["mae"] == 0
    assert out["reviewed"] == out["undefined_picked"] == out["found"] == 1


def test_policy_bonus_uses_full_spatial_covariance():
    from review_policy import risk

    mu = np.zeros((1, 4))
    vec = np.array([1.0, 1.0, 2.0, 3.0])
    cov = np.outer(vec, vec)[None]
    p = Policy(bonus=2.0)
    np.testing.assert_allclose(risk(mu, cov, p), [2.0 * (vec[1:] @ p.weights)])


def test_new_blocks_do_not_mutate_legacy_experiment():
    from designs import BLOCKS

    assert "MD" not in BLOCKS
    assert expand("MD") == ("meanNF", "x28")
