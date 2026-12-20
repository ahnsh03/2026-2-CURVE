"""Keep control sampling, foreground ignore and the GP22 interface testable with no weights."""

import unittest

import numpy as np
import torch
from train_control import (
    CE_WEIGHTS,
    CLASS_WEIGHTS,
    MaskedTwinLiteLoss,
    objective,
    schedule,
    spec,
    training_targets,
)

from quality_estimation.gp22_features import GP22Features
from quality_estimation.spatial_features import SpatialProfile


class ControlTests(unittest.TestCase):
    def test_schedule(self):
        cells = np.repeat(np.arange(6), 24)
        counts = np.zeros((len(cells), 5))
        counts[::3, 3] = 100
        counts[1::3, 4] = 100
        order = schedule(cells, counts, steps=48)
        self.assertEqual(order.shape, (48, 8))
        self.assertTrue(all(len(set(row)) == 8 for row in order))
        self.assertEqual(len(np.unique(order)), len(cells))
        self.assertTrue((counts[order[:, 6], 3] >= 100).all())
        self.assertTrue((counts[order[:, 7], 4] >= 100).all())
        np.testing.assert_array_equal(np.bincount(cells[order.ravel()]), np.full(6, 64))

    def test_ignore_even_with_auxiliary_loss(self):
        planes = torch.ones(1, 6, 2, 6, dtype=torch.uint8)
        planes[:, 0] = torch.tensor([0, 1, 2, 3, 4, 0])
        planes[:, 1, :, -1] = 0
        y, v = training_targets(planes)
        criterion = MaskedTwinLiteLoss(
            task_spec=spec(5),
            road_marking_class_weights=CLASS_WEIGHTS,
            road_marking_tversky_alpha=0.6,
        )
        m = torch.zeros(1, 5, 2, 6, requires_grad=True)

        def loss(z):
            return objective(
                (torch.zeros(1, 2, 2, 6), z), y, v, criterion, torch.tensor(CE_WEIGHTS)
            )

        a = loss(m)
        a.backward()
        self.assertEqual(m.grad[..., 5].abs().max().item(), 0)
        self.assertTrue((m.grad[0, :, 0, :5].diag() < 0).all())
        z = m.detach().clone()
        z[:, 4, :, -1] = 1000
        torch.testing.assert_close(a, loss(z), rtol=0, atol=0)

    def test_softmax_and_compatibility(self):
        profile = SpatialProfile.load()
        x = torch.full((1, 3, 384, 640), 0.5)
        drive = torch.zeros(1, 2, 384, 640)
        mark = torch.zeros(1, 5, 384, 640)
        mark[:, 1] = 1
        old = GP22Features(profile, "cpu")
        new = GP22Features(profile, "cpu", marking_classes=5)
        with self.assertRaises(ValueError):
            old(x, drive, mark)
        base = old(x, drive, mark[:, :4])
        full = new(x, drive, mark)
        self.assertEqual(full.shape, (1, 22))
        self.assertTrue(0 < full[0, 5] < base[0, 5])
        mark[:, 4] = -1000
        np.testing.assert_allclose(new(x, drive, mark), base, atol=1e-6)
        mark[:, 4] = 1000
        symbol = new(x, drive, mark)
        np.testing.assert_equal(symbol[0, [3, 4, 5, 6, 12, 13, 20, 21]], np.zeros(8))

    def test_gp_replacement_preserves_members_and_filters_invalid(self):
        from control_gp import fill_fit

        def data(seq):
            return {"eligible": np.array([i > 0 for i in seq]), "ids": np.array(seq)}

        out, skipped = fill_fit(data([1, -2, 3, -4]), [-5, 6, 7, 8], data)
        np.testing.assert_equal(out["ids"], [1, 3, 6, 7])
        np.testing.assert_equal(skipped, [-2, -4])
        with self.assertRaises(ValueError):
            fill_fit(data([1, -2]), [-5], data)

    def test_gp_metrics(self):
        from control_gp import regression, spatial

        p = np.array([0.1, 0.25, 0.4])
        r = regression(np.array([0.0, np.nan, 0.7]), p, p - 0.11, p + 0.11)
        self.assertEqual(r["n"], 2)
        self.assertEqual(r["coverage90"], 0.5)
        self.assertAlmostEqual(r["mae"], 0.2)
        self.assertAlmostEqual(r["spearman"], 1.0)
        y = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 1, 1, 1]])
        rows = spatial({"eligible": np.array([True, True, True, False]), "y": y}, y)
        self.assertEqual(rows["near_error"]["auc"], 1)
        self.assertIsNone(rows["upper_hood_fp"]["auc"])


if __name__ == "__main__":
    unittest.main()
