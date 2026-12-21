"""Synthetic checks for ranking, isolation and the seven-input scorer."""

import unittest
import numpy as np
from review_alarm import cutoff, tie_hash, trigger
from review_guard import guard, floor_score
from review_blocks import assign
from review_modalities import GROUPS
from review_compact import costs


class Offline(unittest.TestCase):
    def test_guard_extremes(self):
        self.assertEqual(floor_score(np.arange(8)), -np.inf)
        self.assertEqual(floor_score(np.arange(9)), 0)
        self.assertEqual(floor_score(np.arange(19)[::-1]), 1)
        x = np.array([-1.0, -50.0, 90.0, -1.0])
        ids = np.array(["d", "a", "c", "b"])
        empty = np.array([False, True, True, False])
        ranks = guard(x, ids, empty, np.array([False, False, True, False]))
        np.testing.assert_array_equal(ranks, [3, 4, 1, 2])
        with self.assertRaises(ValueError):
            guard(x, ids, empty, ~empty)

    def test_cutoff_uses_only_calibration(self):
        x = np.zeros(12)
        t = np.array([8, 1, 2, 9, 5, 3, 6, 7, 4, 10, 0, 11], dtype=np.uint64)
        q, a = cutoff(x, t, 10)
        np.testing.assert_array_equal(q, [True, False])
        x[-1] = -1000
        q, b = cutoff(x, t, 10)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(q, [True, True])

    def test_future_images_do_not_change_previous_decisions(self):
        rand = np.random.default_rng(108)
        x = rand.normal(size=(140, 18))
        x[:, 11] = rand.integers(0, 2, len(x))
        y = rand.uniform(0, 1, 80)
        ids = tie_hash([f"id-{i}" for i in range(60)])
        ref, _, _ = trigger(x[:80], y, x[80:120], x[120:130], ids[:50])
        after, _, _ = trigger(x[:80], y, x[80:120], x[120:], ids)
        for key in ref:
            np.testing.assert_array_equal(ref[key], after[key][:10])

    def test_compact_ignores_non_lane_columns(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(110, 24))
        x[:, 11] = rng.integers(0, 2, len(x))
        y = rng.random(90)
        proxy = rng.random(90) < 0.5
        ids = np.arange(20).astype(str)
        a, ra = costs(x[:90], y, proxy, x[90:], ids)
        x[:, [i for i in range(24) if i not in GROUPS["prediction_7"]]] = np.nan
        b, rb = costs(x[:90], y, proxy, x[90:], ids)
        np.testing.assert_array_equal(a, b)
        for name in ra:
            np.testing.assert_array_equal(ra[name], rb[name])

    def test_identical_image_and_prefix_are_kept_together(self):
        table = [dict(id=f"{j}-shot", sha256=str(j)) for j in range(10000)]
        table[1]["sha256"] = "0"
        table[2]["id"] = "1-other"
        prefix, fold = assign(table)
        self.assertEqual(len(set(prefix[:3])), 1)
        for row in fold:
            self.assertEqual(len(set(row[:3])), 1)
            np.testing.assert_array_equal(np.bincount(row), np.full(5, 2000))


if __name__ == "__main__":
    unittest.main()
