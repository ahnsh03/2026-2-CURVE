"""Offline numerical and policy tests. No simulator, image files or network required."""

import numpy as np
import pytest
from archive import DOCS, read
from assess import indicators, replicate
from blind import code
from designs import BLOCKS, columns, expand, matrix, views
from geometry import COLUMNS, mask_stats
from search import folds, metrics
from single20 import SPEC, transform
from study import W, choose, design, factors


def dummy():
    scopes = ("all", "near", "far", "off", "road", "left", "right", "middle", "bottom")
    fields = (
        "area mass stop yellow outside remote remote_prob out1 fringe missed_paint uncovered "
        "stop_uncertain gray texture dark gray2 lane_contrast lane_edge lane_bright unsupported "
        "uncertain ambiguity weak strong core perimeter_x perimeter_y border core_weak in1 "
        "in2 out2 in4 out4"
    ).split() + [
        v + "_" + k for v in ("flip", "shift", "light") for k in ("added", "lost", "new", "gone")
    ]
    raw = {k: np.zeros((4, len(scopes))) for k in fields}
    raw["area"][:] = 100
    raw["mass"][1:, 1] = 20
    raw["mass"][1:, 2] = 10
    raw["mass"][1:, 7:] = 10
    raw["in1"][:] = raw["mass"] * 0.8
    raw["out1"][1:, 1] = 4
    raw["out1"][1:, 7:] = 2
    raw["flip_added"][2, 1] = 10
    raw["flip_lost"][2, 1] = 3
    rng = np.random.default_rng(103)
    nf = rng.random((4, 2)).astype(np.float32)
    x = rng.normal(size=(4, 28))
    x[:, 27] = nf[:, 0] - nf[:, 1]
    return (
        dict(
            x=x,
            nf=nf,
            new=np.stack(list(raw.values()), axis=2).reshape(4, -1),
            geom=np.zeros((4, len(COLUMNS))),
        ),
        [s + "." + k for s in scopes for k in fields],
        raw,
    )


def test_single_precision_and_empty():
    d, names, raw = dummy()
    values = columns(d, names)
    x = matrix(values, SPEC)
    assert x.shape == (4, 20)
    np.testing.assert_array_equal(x, transform(raw))
    assert not x[0].any()
    assert values["near.soft1"][1] == pytest.approx(0.4)
    assert values["far.soft1"][1] == pytest.approx(8 / 26)
    assert values["near.flip_dist"][2] == pytest.approx(13 / 46)
    np.testing.assert_array_equal(x[1], x[2])
    assert all(np.isfinite(matrix(values, k)).all() for k in BLOCKS)
    assert views(SPEC) == []
    assert views(SPEC + " light flipT") == ["flip", "light"]
    with pytest.raises(ValueError):
        expand("S Q")


def test_blind_inputs_and_controls():
    d, names, _ = dummy()
    expected = matrix(columns(d, names), SPEC)
    for i, v in [("base", "G2-0"), ("base D", "G2-1"), ("base NF", "G2-2"), ("original", "G1-1")]:
        np.testing.assert_array_equal(matrix(columns(d, names), i), design(d["x"], v, factors(d["nf"])))
    d.update(y=np.full((4, 4), np.nan), critical=np.ones(4, bool), session=np.arange(4))
    d["x"][:] = 70
    d["nf"][:] = -1
    np.testing.assert_array_equal(expected, matrix(columns(d, names), SPEC))


def test_mask_features():
    m = np.zeros((360, 640), np.uint8)
    empty = np.array(mask_stats(np.packbits(m, axis=1)))
    assert np.isfinite(empty).all()
    m[220:280, 200:204] = 1
    result = dict(zip(COLUMNS, mask_stats(np.packbits(m, axis=1))))
    assert result["progress"] == pytest.approx(60 / 178)
    assert result["traces"] == pytest.approx(np.log(2))
    assert result["largest"] == pytest.approx(240 / 256)


def test_gates_ties_and_development_policy():
    rng = np.random.default_rng(222)
    ids = np.array([str(k) for k in rng.permutation(120)])
    data = dict(
        ids=ids,
        group=rng.integers(0, 4, len(ids)),
        tie=ids.argsort().argsort(),
        y=rng.random((len(ids), 4)),
        critical=rng.random(len(ids)) < 0.3,
        panels={"a": [np.arange(len(ids))]},
    )
    for mu in (np.zeros(120), np.ones(120), rng.random(120)):
        errors = rng.integers(0, 4, (120, 3)) / 4
        ref = np.sort(errors @ W)
        idx, rank, _ = choose(ids, mu, errors, ref, data["group"], 24)
        result = metrics(data, np.column_stack((mu, rank)))
        assert result["a_hits"] == data["critical"][idx].sum()
        assert result["a_mae"] == pytest.approx(np.mean(abs(mu - data["y"][:, 0])))


def test_resample_exact_budget_and_boundary():
    weights = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 3, 1, 1, 1, 1, 1, 1, 1, 1]])
    flags = np.array([False, True] + [False] * 8)
    order = np.arange(10)
    np.testing.assert_allclose(replicate(weights, order, flags, 2), [1, 1.4 / 2.4 * 2])
    np.testing.assert_allclose(replicate(weights, order, np.ones(10, bool), 2), [2, 2])


def test_scope_of_quality_and_error_targets():
    d = {
        k: np.zeros(5, bool)
        for k in ("near_fn", "near_fp", "off_fp", "far_error", "HH", "low", "HH_case")
    }
    d.update(
        y=np.array([[0.2], [np.nan], [0.0], [0.8], [1.0]]), critical=np.array([0, 1, 0, 1, 0], bool)
    )
    pred = dict(mu=np.array([0.3, 1, 0, 0.7, 1]), picked=np.array([0, 1, 0, 0, 0], bool))
    row = indicators(d, pred, slice(None), pred["picked"])
    assert row["defined"] == 4 and row["found"] == 1 and row["recall"] == 0.5
    assert row["MAE"] == pytest.approx(0.05)


def test_folds_and_preserved_decisions():
    session = np.repeat(np.arange(31), np.arange(1, 32))
    groups = folds(session)
    assert len(groups) == 3
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(session)))
    assert sum(len(set(session[h])) for h in groups) == 31
    plan = read(DOCS / "quality-inputs-20261219" / "plan.json")
    assert plan["code"] == code()
    assert plan["recipes"]["single"]["spec"] == SPEC
    for r in plan["recipes"].values():
        assert list(expand(r["spec"])) == r["columns"] and views(r["spec"]) == r["views"]


def test_alternative_matches_removal_before_fitting():
    from single20 import without_lane_contrast

    d, names, _ = dummy()
    wide = columns(d, names)
    result = without_lane_contrast(matrix(wide, SPEC))
    assert result.shape == (4, 17)
    np.testing.assert_array_equal(result, matrix(wide, SPEC.replace(" P ", " ")))
    with pytest.raises(ValueError):
        without_lane_contrast(np.ones((2, 17)))


def test_budget_sensitivity_agrees_with_weighted_prefix():
    from budget_check import counts

    rng = np.random.default_rng(20261221)
    w = rng.integers(0, 5, (31, 100))
    rank = rng.permutation(100)
    flags = rng.random(100) < 0.3
    observed = counts(w, rank, flags)
    np.testing.assert_allclose(observed[:, 2], replicate(w, rank, flags, 20), atol=1.0e-12)
    for j, rate in enumerate((5, 10, 20)):
        for i, line in enumerate(w):
            duplicates = np.repeat(flags[rank], line[rank])
            k = len(duplicates) * rate / 100
            prefix = duplicates[: int(k)].sum() + (k - int(k)) * duplicates[int(k)]
            assert observed[i, j] == pytest.approx(prefix * 100 / len(duplicates))


def test_fixed_alternatives_need_no_missing_static_columns():
    from fixed_check import KEYS

    plan = read(DOCS / "quality-inputs-20261219" / "plan.json")
    for k in KEYS:
        cfg = plan["recipes"][k]
        assert set(cfg["columns"]).isdisjoint({"x" + str(i) for i in range(1, 11)})
        assert not any(col.startswith("mask.") for col in cfg["columns"])
