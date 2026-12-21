"""Small deterministic checks for the post-ranking integrity reports."""

import unittest

import numpy as np

from compact_groups import retained
from compact_ledger import split_outcomes
from review_mask_support import stats


class LedgerTest(unittest.TestCase):
    def test_all_four_cases(self):
        cases = split_outcomes(
            np.array([0.0, 0.0, np.nan, 0.25]),
            np.array([0, 4, 0, 6]),
            np.array([5, 0, 0, 4]),
        )
        for j, vector in enumerate(cases.values()):
            self.assertEqual(list(np.flatnonzero(vector)), [j])

    def test_group_and_exact_duplicate(self):
        labels = [
            dict(id="c-02", sha256="02"),
            dict(id="a-11", sha256="11"),
            dict(id="b-04", sha256="04"),
            dict(id="c-01", sha256="01"),
            dict(id="e-11", sha256="11"),
        ]
        use = retained(labels, {"b"})
        self.assertEqual(use["original"].sum(), 5)
        self.assertEqual(np.flatnonzero(use["distinct"]).tolist(), [0, 1, 3])
        self.assertEqual(np.flatnonzero(use["one_per_prefix"]).tolist(), [1, 3])

    def test_horizontal_runs_never_cross_rows(self):
        image = np.zeros((12, 9), bool)
        image[6, 5:] = True
        image[7, :3] = True
        image[7, 6] = True
        image[9, :] = True
        info = stats(image)
        self.assertEqual(info["pixels"], 17)
        self.assertEqual(info["spans"], 4)
        self.assertEqual(info["median_span"], 3.5)
        self.assertEqual(info["band1"], 3.0)
        self.assertEqual(info["band2"], 9.0)
        self.assertTrue(np.isnan(info["band3"]))

    def test_silent_empty(self):
        info = stats(np.zeros((12, 9), bool))
        self.assertTrue(np.isnan(info["median_span"]))
        self.assertEqual(info["spans"], 0)


if __name__ == "__main__":
    unittest.main()
