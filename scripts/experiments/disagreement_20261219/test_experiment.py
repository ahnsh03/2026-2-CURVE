"""Regression tests with synthetic inputs, no experiment volume or CUDA required."""

import numpy as np
import pytest

from extract import GEOMETRY, masks, summaries
from replay import geometry, rotate
from study import VARIANTS, cases, choose, design, factors, fit, targets, thresholds
from quality_estimation.roi10 import reduce_heads
from quality_estimation.selected_region_features import extract_selected_features
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP


def test_original_reduction_masks_and_denominator():
    profile = SpatialProfile.load()
    regions = masks(profile)
    rng = np.random.default_rng(110)
    drive = rng.integers(2, size=(384, 640), dtype=np.uint8)
    q = rng.uniform(size=(4, 384, 640)).astype(np.float32)
    q /= q.sum(0)
    heads = reduce_heads(drive, q, GEOMETRY)
    assert set(np.unique(heads[:2])) == {0, 64, 128, 191, 255}
    columns = [
        "near_left.drivable_fraction",
        "near_right.drivable_fraction",
        "near_minus_far.lane_drivable_disagreement",
    ]
    original = extract_selected_features(np.zeros((720, 1280, 3), np.uint8), heads, profile, columns)
    left, right, n, f = summaries(heads[:2], regions)
    np.testing.assert_array_equal([left, right, n - f], original)
    planes = np.zeros_like(heads[:2])
    planes[1, regions[0]] = 255
    planes[1, regions[3]] = 255
    planes[0, regions[3]] = 255
    _, _, n, f = summaries(planes, regions)
    assert n == np.float32(regions[0].sum() / regions[2].sum()) and f == 0
    with pytest.raises(ValueError):
        summaries(planes.astype(float), regions)


def test_eight_designs_and_no_zero_fill():
    x = np.arange(28, dtype=float)[None, :] + 1
    v = factors(np.array([[0.75, 0.25]], np.float32))
    np.testing.assert_array_equal(v, [[0.75, 0.25, 0.5, 0.5]])
    for name, width in zip(VARIANTS, [27, 28, 29, 29, 25, 26, 27, 27]):
        base = [i for i in range(1, 28) if name[1] == "1" or i not in (11, 16)]
        suffix = [[], [28], [0.75, 0.25], [0.5, 0.5]][int(name[-1])]
        observed = design(x, name, v)
        assert observed.shape == (1, width)
        np.testing.assert_array_equal(observed[0], base + suffix)


def test_geometry_including_latent_variances_and_constants():
    rng = np.random.default_rng(19)
    data = {}
    for split, size in (("fit", 50), ("eval", 23)):
        nf = rng.uniform(size=(size, 2)) * [0.05, 0.002]
        data[split] = dict(
            x=rng.normal(size=(size, 28)), values=factors(nf), y=rng.uniform(size=(size, 4))
        )
    x, y = data["fit"]["x"], data["fit"]["y"]
    original = SpatialQualityGP(4.0, 0.02, 0.5).fit(x, y)
    for group in ("G1", "G2"):
        ac, ab = geometry(original, data, group)
        for k in ac:
            if k.endswith("_max"):
                assert ac[k] < 1e-10
                assert ab[k] > 1e-8
    np.testing.assert_allclose(rotate(rotate(x)), x, atol=1e-14)
    x[:, 0] = 0
    assert fit(original, x, y, "auto").length_ == 4 * np.sqrt(27)
    assert fit(original, x, y, "fixed").length_ == pytest.approx(original.length_)


def test_fit_only_cutoffs_and_ties():
    v = factors(np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=np.float32))
    assert cases(v, thresholds(v[:1])).tolist() == ["LL_small", "HH_small", "HL", "LH"]
    idx, ranks, count = choose(
        np.array(["z", "x", "a", "b"]),
        np.array([0.5, 0.49, 0.1, 0.71]),
        np.ones((4, 3)),
        np.array([1.0, 1.75, 2.0]),
        np.array([0, 0, 1, 1]),
        budget=3,
    )
    assert count == 2
    np.testing.assert_array_equal(idx, [2, 1, 0])
    np.testing.assert_array_equal(ranks, [0.5] * 4)


def test_strict_event_boundaries_far_only_and_empty_union():
    raw = np.zeros((6, 9, 4), int)
    raw[0, 6] = [200, 159, 0, 0]
    raw[1, 7] = [200, 160, 50, 40]
    raw[2, 6] = [0, 0, 50, 39]
    raw[3, 4] = [0, 0, 50, 39]
    raw[4, 0] = [0, 0, 50, 0]
    raw[4, 8] = [0, 0, 50, 0]
    raw[5, 8] = [0, 0, 99, 0]
    counts = np.ones((6, 3))
    counts[0] = 0
    y, valid, flags = targets(dict(raw=raw, visible=raw, counts=counts))
    assert np.isnan(y[0, 0]) and not valid[0] and not valid[5]
    np.testing.assert_array_equal(flags["critical"], [1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(y[:, 2], [0, 0, 0, 1, 0, 0])


def test_covariance_explains_metric_change():
    from evaluate import metric_weights

    nf = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    equal = metric_weights(factors(nf), factors(nf))
    np.testing.assert_allclose([equal["B_NN"], equal["B_FF"], equal["B_NF"]], [1, 1, 0], atol=1e-14)
    nf[:, 1] *= 2
    scaled = metric_weights(factors(nf), factors(nf))
    np.testing.assert_allclose([scaled["B_NN"], scaled["B_FF"]], [0.4, 1.6])
    assert scaled["max_abs_rounding_z"] == 0


def test_calibration_and_selection_are_blind_to_candidate_targets():
    from study import score

    rng = np.random.default_rng(100)
    train = dict(x=rng.normal(size=(24, 28)), y=rng.uniform(size=(24, 4)))
    model = SpatialQualityGP(4, 0.02, 0.5).fit(train["x"], train["y"])
    test = dict(
        ids=np.arange(3005).astype(str), group=np.zeros(3005, int), x=rng.normal(size=(3005, 28))
    )
    cal = dict(x=rng.normal(size=(15, 28)), y=rng.uniform(size=(15, 4)))
    data = dict(fit=train, cal=cal, eval=test)
    a = score(model, data, "G1-1", "auto")
    test.update(y=np.full((3005, 4), np.nan), flags=None)
    b = score(model, data, "G1-1", "auto")
    for key in ("selected", "mu", "rank", "reference", "interval"):
        np.testing.assert_array_equal(a[key], b[key])
