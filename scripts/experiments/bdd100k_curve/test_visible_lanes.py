"""Guard the distinction between observed lane overlap and the frozen GP rank."""

import unittest

import numpy as np

from visible_lanes import PAIRS, measure


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        self.gt = self.p.T
        self.record = dict(
            id="test",
            weather="unknown",
            timeofday="night",
            scene="highway",
            tp=1,
            fp=1,
            fn=1,
            iou=1 / 3,
            rank_gp7_low_42=2000,
            rank_gp7_low_43=2001,
            rank_gp7_low_44=1,
        )

    def test_rank_inclusive_independent_of_observed_iou(self):
        row = measure(b"raw", self.p, self.gt, self.record)
        self.assertEqual(row["iou"], 1 / 3)
        self.assertEqual(row["selected_42"], 1)
        self.assertEqual(row["selected_seeds"], 2)

    def test_reject_stale_counts_and_empty_examples(self):
        for gt in (self.p, np.zeros_like(self.p)):
            with self.assertRaises(ValueError):
                measure(b"raw", self.p, gt, self.record)

    def test_distinct_photos_and_pair_filenames(self):
        self.assertEqual(len({pair[0] for pair in PAIRS}), len(PAIRS))
        self.assertEqual(
            len({uid for pair in PAIRS for uid in pair[2:]}), 2 * len(PAIRS)
        )
