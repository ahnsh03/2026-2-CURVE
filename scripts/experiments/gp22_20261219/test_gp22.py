"""CPU-only tests. No simulator, model artifacts or evaluation labels required."""

import numpy as np
import pytest
from enrich import Sampling, sample
from iou_cv import partition
from policy22 import ORIGINAL, Choice, balanced, ranking
from pool22 import COLS, config
from predict22 import inputs
from study import W, choose


def test_offline_schema():
    cfg = config()
    assert cfg["columns"][-2:] == ["N", "F"]
    assert len(set(COLS)) == 22
    assert all("drivable_fraction" not in k for k in COLS)
    assert cfg["profile"] == "selected" and cfg["budget"] == 0.2


@pytest.mark.parametrize("corrupt", ["width", "columns", "nan", "duplicate", "group", "negative"])
def test_bad_input(tmp_path, corrupt):
    row = dict(
        ids=np.array(["id2", "id1"]), x=np.zeros((2, 22)), columns=COLS, group=[0, 3], parent="abc"
    )
    path = tmp_path / "tiny.npz"
    np.savez(path, **row)
    assert inputs(path)[1].shape == (2, 22)
    if corrupt == "width":
        row["x"] = np.zeros((2, 28))
    if corrupt == "columns":
        row["columns"] = COLS[::-1]
    if corrupt == "nan":
        row["x"][0, 0] = np.nan
    if corrupt == "duplicate":
        row["ids"][0] = "id1"
    if corrupt == "group":
        row["group"] = [0, 4]
    if corrupt == "negative":
        row["group"] = [-1, 0]
    np.savez(path, **row)
    with pytest.raises(ValueError):
        inputs(path)


def training_pool():
    ids = np.r_[np.arange(2000), np.arange(1400, 2000)]
    y = np.full((len(ids), 4), 0.8)
    y[1400:1412, 0] = 0.1
    y[1412:1420, 0] = 0.33
    y[2000:, 0] = 0.01
    y[0, 0] = 0.0
    d = dict(
        ids=ids,
        member=ids < 1400,
        valid=np.ones(len(ids), bool),
        session=ids % 50,
        road=(ids % 50) % 5,
        y=y,
        kind=np.where(np.arange(len(ids)) >= 2000, "dark", "reserve"),
    )
    d["valid"][1400] = False
    return d


def test_quota_moderate_and_holdout():
    d = training_pool()
    train = np.setdiff1d(np.arange(len(d["ids"])), [1401])
    rule = Sampling("native_quota", 512, False, 12)
    ix = sample(d, train, rule)
    assert len(set(d["ids"][ix])) == 1912
    np.testing.assert_array_equal(ix[:1400], np.arange(1400))
    assert set(ix[1400:1410]) == set(range(1402, 1412))
    assert np.all(d["y"][ix[1410:1412], 0] == 0.33)
    assert (d["kind"][ix] == "reserve").all()
    assert 1401 not in ix and 1400 not in ix
    np.testing.assert_array_equal(sample(d, train, rule), ix)


def test_augmented_and_native_are_not_independent():
    d = training_pool()
    rule = Sampling("mixed", 24, True)
    ix = sample(d, np.arange(len(d["ids"])), rule)
    assert len(ix) == len(set(d["ids"][ix])) == 1400 and 0 in ix
    for unit in ("road", "session"):
        for train, hold in partition(d, unit):
            ix = sample(d, train, rule)
            assert not set(d["ids"][ix]) & set(d["ids"][hold])
            assert not set(d["session"][ix]) & set(d["session"][hold])


def test_policy_and_id_ties():
    rng = np.random.default_rng(13)
    ids = rng.permutation(100)
    group = ids % 4
    y = rng.integers(0, 10, (100, 4)) / 10
    z = dict(mean=y, cov=np.zeros((100, 4, 4)))
    ref = dict(mean=y[:40])
    expected, _, _ = choose(ids, y[:, 0], y[:, 1:], np.sort(ref["mean"][:, 1:] @ W), group, budget=100)
    np.testing.assert_array_equal(ranking(ORIGINAL, z, ref, group, ids), expected)
    rule = Choice(mode="rank", far=0)
    a = ranking(rule, z, ref, group, ids)
    y[:, 0] = 1 - y[:, 0]
    y[:, 2] = 1 - y[:, 2]
    np.testing.assert_array_equal(a, ranking(rule, z, ref, 3 - group, ids))


def test_balanced_samples():
    p = np.repeat(["day", "transition", "night"], [90, 12, 10])
    ix = balanced(p, 37)
    assert ix.shape == (12, 100)
    for rows in ix:
        assert len(set(rows)) == 100
        assert [sum(p[rows] == v) for v in ("day", "transition", "night")] == [80, 10, 10]


def test_environment_ids_survive_equal_thresholds_and_ood(tmp_path):
    from environment_fields import review_fields

    fields = review_fields(np.arange(5), [False, False, False, False, True])
    np.testing.assert_array_equal(fields["review_group"], [0, 0, 1, 2, 3])
    np.testing.assert_array_equal(fields["review_threshold"], [.5, .5, .7, .7, .6])
    row = dict(ids=np.array(list("abcde")), columns=COLS, x=np.zeros((5, 22)), parent="a")
    path = tmp_path / "panel.npz"
    np.savez(path, **row, **fields)
    _, _, loaded, _ = inputs(path)
    for key, values in fields.items():
        np.testing.assert_array_equal(loaded[key], values)
    assert loaded["environment_cluster"][4] == 4
    assert loaded["environment_ood"][4]


@pytest.mark.parametrize("bad", [
    dict(review_group=[1, 1]), dict(environment_cluster=[2, 5]),
    dict(environment_ood=[0, 1]), dict(review_threshold=[.50, .70]),
    dict(group=[1, 1]), dict(environment_ood=[False]),
])
def test_inconsistent_environment_rejected(tmp_path, bad):
    from environment_fields import review_fields

    fields = review_fields([2, 3], [False, False])
    fields.update(bad)
    path = tmp_path / "broken.npz"
    np.savez(path, ids=["a", "b"], columns=COLS, x=np.zeros((2, 22)), parent="a", **fields)
    with pytest.raises(ValueError):
        inputs(path)


def test_rgb_alignment_and_incomplete_records(tmp_path):
    from environment_fields import fixed_rgb, from_rgb
    from quality_estimation.compact_environment import RAW_COLUMNS

    path = tmp_path / "env.npz"
    raw = np.random.default_rng(42).uniform(0, 1, (3, 12))
    np.savez(path, ids=["b", "c", "a"], columns=RAW_COLUMNS, env=raw)
    result = fixed_rgb(path, np.array(["a", "b"]))
    for key, values in from_rgb(raw[[2, 0]]).items():
        np.testing.assert_array_equal(result[key], values)
    for ids in (["a", "a"], ["a", "d"]):
        with pytest.raises(ValueError):
            fixed_rgb(path, np.array(ids))
    np.savez(path, ids=["b", "b", "a"], columns=RAW_COLUMNS, env=raw)
    with pytest.raises(ValueError):
        fixed_rgb(path, np.array(["a", "b"]))

    row = dict(ids=["a", "b"], columns=COLS, x=np.zeros((2, 22)), parent="a", group=[1, 1])
    np.savez(path, **row)
    assert "environment_cluster" not in inputs(path)[2]
    np.savez(path, **row, review_group=[1, 1])
    with pytest.raises(ValueError):
        inputs(path)


def test_restored_fixed_join_preserves_ood_center(tmp_path):
    from archive import PRIMARY, sha
    from environment_fields import fixed_path, review_fields
    from restore_environment import write

    path = fixed_path(tmp_path)
    fields = review_fields([4, 2, 3], [True, False, False])
    data = dict(ids=["c", "b", "a"], **fields,
                environment_sha256=sha(PRIMARY / "environment/compact_state.npz"),
                policy_sha256=sha(PRIMARY / "policy.json"))
    write(path, **data)
    write(path, **data)
    with pytest.raises(ValueError):
        write(path, **dict(data, ids=["b", "a", "c"]))
    panel = tmp_path / "fixed_test.npz"
    row = dict(ids=["a", "b", "c"], columns=COLS, x=np.zeros((3, 22)), parent="a")
    np.savez(panel, **row, group=[1, 1, 3])
    _, _, restored, _ = inputs(panel, tmp_path)
    np.testing.assert_array_equal(restored["environment_cluster"], [3, 2, 4])
    np.testing.assert_array_equal(restored["environment_ood"], [False, False, True])
    np.testing.assert_array_equal(restored["review_group"], [2, 1, 3])
    np.testing.assert_array_equal(restored["review_threshold"], [.7, .7, .6])
    np.savez(panel, **row, group=[0, 1, 3])
    with pytest.raises(ValueError):
        inputs(panel, tmp_path)
