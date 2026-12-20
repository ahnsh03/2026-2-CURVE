"""Guard the comparison against sampling, masking and aggregation drift."""

import unittest

import numpy as np
import torch

from eval_pair import count_batch, regions
from pair_metrics import aggregate, balanced, background, part
from train_pair import learning_rate, schedule, STEPS, N


class PairTests(unittest.TestCase):
    def test_order_and_rate(self):
        order = schedule()
        self.assertEqual(order.shape, (10000, 8))
        expected = np.random.default_rng(20261205)
        for i in range(3):
            np.testing.assert_array_equal(
                order.ravel()[i * N : (i + 1) * N], expected.permutation(N)
            )
        np.testing.assert_array_equal(
            order.ravel()[3 * N :], expected.permutation(N)[:1997]
        )
        self.assertEqual(learning_rate(200), 0.0005)
        self.assertAlmostEqual(learning_rate(1), 0.0005 / 200)
        self.assertEqual(learning_rate(STEPS), 0)

    def test_masked_and_out_of_range_errors(self):
        g = torch.zeros((1, 6, 1, 8), dtype=torch.uint8)
        g[0, 0, 0] = torch.tensor([1, 2, 3, 4, 0, 0, 0, 0])
        g[:, 1, :, :6] = 1
        g[:, 2, :, :5] = 1
        g[:, 3, :, 6] = 1
        g[:, 4, :, 6] = 1
        pred = torch.tensor([[[2, 0, 3, 4, 2, 1, 1, 1]]])
        drive = torch.ones_like(pred)
        roi = torch.tensor([[0, 1, 2, 3, 8, 0, 0, 255]])
        row = count_batch(pred, drive, g, roi, True)[0]
        self.assertEqual((row["lane_tp"], row["lane_fp"], row["lane_fn"]), (1, 1, 1))
        self.assertEqual(
            (row["symbol_tp"], row["stop_tp"], row["drive_tp"], row["drive_fp"]),
            (1, 1, 1, 0),
        )
        self.assertEqual(
            (row["upper_fp"], row["hood_fp"], row["combined_outside_fp"]), (1, 1, 1)
        )
        self.assertNotIn("symbol_tp", count_batch(pred, drive, g, roi, False)[0])
        self.assertEqual(background([row])["combined"]["fp"], 2)

    def test_empty_stop(self):
        stats = aggregate([dict(stop_tp=0, stop_fp=42, stop_fn=0)], "stop")
        self.assertIsNone(stats["recall"])
        self.assertIsNone(stats["iou"])
        self.assertEqual(stats["false_alarm_frames"], 1)
        self.assertEqual(stats["false_alarm_pixels"], 42)

    def test_grouping(self):
        rows = []
        for r in range(3):
            for w in range(6):
                for h in range(24):
                    for i in range(5):
                        # Day cells have pooled IoU 1/2. Frame averaging would give 1/5.
                        hit = 4 if i == 0 and part(h) == "day" else 0
                        rows.append(
                            dict(
                                id=len(rows),
                                road=r,
                                weather=str(w),
                                hour=h,
                                lane_tp=hit,
                                lane_fn=0 if hit else 1,
                                lane_fp=0,
                            )
                        )
        result, cells = balanced(rows)
        self.assertEqual(len(cells), 432)
        self.assertAlmostEqual(result["mean18"], 1 / 6)
        self.assertEqual(result["worst4"], 0)
        self.assertEqual(result["daypart"]["day"], 0.5)
        self.assertEqual(result["daypart"]["transition"], 0)
        rows[-1]["id"] = rows[0]["id"]
        with self.assertRaises(ValueError):
            balanced(rows)

    def test_roi_padding(self):
        r = regions()
        self.assertTrue((r[:12] == 255).all() and (r[372:] == 255).all())
        self.assertFalse((r[12:372] == 255).any())
