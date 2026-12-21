"""Synthetic edge cases. These numbers are never pooled with BDD evidence."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from bddio import binary, image, seal, verify
from evaluate import bootstrap, hit
from metrics import flags, ratios, score
from protocol import FEATURES
from rank import order


class ProtocolTest(unittest.TestCase):
    def test_affine(self):
        from refit import affine

        x = np.arange(4.0)
        self.assertEqual(affine(x, -x), (0.0, -1.5))
        self.assertEqual(affine(x, x * 2 - 1), (2.0, -1.0))
        self.assertEqual(affine(x * 0, x), (0.0, 1.5))

    def test_runtime_gate_ties_and_backfill(self):
        from quality_estimation.joint_review import JointReview

        ids = np.asarray(["b", "z", "a", "c", "d"])
        mu = np.asarray([0.6, 0.4, 0.6, 0.49, 0.41])
        pred = dict(
            priority_percentile=np.array([1, 0.4, 1, 0.4, 0.7]),
            quality_below_cutoff=mu < 0.5,
            estimated_iou=mu,
            effective_predicted_IoU_cutoff=np.full(5, 0.5),
            review_score=mu,
        )
        selected, _, _ = JointReview.select_with_features(None, ids, pred, 4, None)
        self.assertEqual(ids[selected].tolist(), ["d", "c", "z", "a"])

    def test_bundle(self):
        from refit import review

        from quality_estimation.gp22_features import COLUMNS
        from quality_estimation.joint_review import JointReview

        rt = review()
        self.assertEqual(tuple(rt.columns), COLUMNS)
        self.assertEqual(len(COLUMNS), 22)
        with self.assertRaises(ValueError):
            JointReview(rt.root, dict(rt.identity, checkpoint_sha256="0" * 64))

    def test_binary_author_labels(self):
        m = np.zeros((720, 1280), np.uint8)
        m[0, 0:8:2] = [0, 1, 2, 255]
        small, _, _ = binary(cv2.imencode(".png", m)[1].tobytes())
        self.assertEqual(small[0, :4].tolist(), [0, 0, 1, 1])

    def test_empty(self):
        a = np.zeros((3, 28800), np.uint8)
        b = a.copy()
        a[1, 30] = 1
        b[2, 100] = 255
        y = score(a, b)
        self.assertTrue(np.isnan(y["iou"][0]))
        self.assertEqual(y["iou"][1:].tolist(), [0, 0])
        self.assertFalse(y["low"][0])

    def test_tolerance(self):
        mask = np.zeros((3, 360, 640), np.uint8)
        mask[:, 260:280, 300:310] = 1
        pred = np.stack([np.roll(mask[i], i, axis=1) for i in range(3)])
        y = score(*[np.packbits(m.reshape(3, -1), axis=1) for m in (pred, mask)])
        self.assertEqual(y["tp"].tolist(), [200, 180, 160])
        np.testing.assert_allclose(y["f1"], [1.0, 1.0, 0.9])
        self.assertFalse(y["event"].any())

    def test_boundaries(self):
        s = np.zeros((3, 9, 4), np.int64)
        s[:, 6] = [[199, 0, 49, 0], [200, 160, 50, 40], [200, 159, 50, 39]]
        s[:, 8, 2:] = [[99, 0], [100, 80], [100, 79]]
        f = flags(s)
        for k in ["near_fn", "near_fp", "off_fp"]:
            self.assertEqual(f[k].tolist(), [False, False, True])

    def test_event_definition(self):
        mask = np.zeros((4, 360, 640), np.uint8)
        mask[0, 256:266, 310:330] = 1
        mask[1, 255:260, 300:310] = 1
        mask[2, 12:22, 300:310] = 1
        mask[3, 175:185, 300:320] = 1
        pred = mask.copy()
        pred[[0, 3]] = 0
        truth = mask.copy()
        truth[[1, 2]] = 0
        y = score(*[np.packbits(m.reshape(4, -1), axis=1) for m in (pred, truth)])
        self.assertEqual(y["event"].tolist(), [True, True, True, False])
        self.assertTrue(y["far"][3])

    def test_geometry(self):
        a = np.zeros((720, 1280, 3), np.uint8)
        a[:, :, 2] = 255
        b = image(cv2.imencode(".png", a)[1].tobytes())
        self.assertTrue((b[12:-12] == [255, 0, 0]).all())
        self.assertTrue((b[:12] == 114).all() and (b[-12:] == 114).all())
        a = np.zeros(a.shape[:2], np.uint8)
        a[:100, 0:4] = 255
        m, n, v = binary(cv2.imencode(".png", a)[1].tobytes())
        self.assertEqual((n, m.sum(), v), (400, 100, 255))

    def test_counters(self):
        s = hit(100, 20, 30, 15)
        self.assertEqual(
            [s[k] for k in ("precision", "recall", "lift", "diff_pp")],
            [0.75, 0.5, 2.5, 45.0],
        )
        self.assertTrue(np.isnan(hit(100, 20, 0, 0)["recall"]))
        self.assertTrue(np.isnan(float(ratios(0, 0))))

    def test_order(self):
        self.assertEqual(
            order(np.array(["z", "a", "c"]), np.array([0.5, 0.5, 0.1])).tolist(),
            [2, 1, 0],
        )
        with self.assertRaises(ValueError):
            order(np.array(["x", "x"]), np.array([0, 0]))

    def test_tamper(self):
        with tempfile.TemporaryDirectory() as tmp, patch("bddio.R", Path(tmp)):
            a = Path(tmp) / "a"
            p = Path(tmp) / "p"
            a.write_bytes(b"1")
            seal(p, [a])
            verify(p)
            a.write_bytes(b"2")
            with self.assertRaises(ValueError):
                verify(p)

    def test_features(self):
        self.assertEqual(len(set(FEATURES)), 20)
        self.assertEqual(FEATURES[-2:], ["N", "F"])
        self.assertFalse({"near.yellow", "near.log_stop"} & set(FEATURES))

    def test_bootstrap(self):
        y = np.r_[np.ones(20, int), np.zeros(80, int)]
        v = list(bootstrap(y, {"Entropy": np.arange(100), "gp": np.arange(100)}))
        self.assertEqual(v[-1]["upper_pp"], 0.0)
        self.assertGreater(v[0]["lower_pp"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
