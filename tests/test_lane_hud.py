"""The primary display follows recorder state and never paints stale GP results."""

import base64
import unittest

import cv2
import numpy as np

from quality_estimation.lane_hud import AUDIT, appearance, decode_mask, recording_state
from quality_estimation.ros_event_monitor import render_hud


def png(values):
    return base64.b64encode(cv2.imencode(".png", values)[1]).decode("ascii")


class LaneHUDTest(unittest.TestCase):
    def setUp(self):
        image = np.full((720, 1280, 3), 120, np.uint8)
        self.source = {
            "data": cv2.imencode(".jpg", image)[1].tobytes(),
            "elapsed": 10.0,
        }
        self.response = {
            "marking_class_mask_png": png(np.ones((360, 640), np.uint8)),
            "prediction": {
                "estimated_iou": 0.41,
                "effective_predicted_IoU_cutoff": 0.5,
                "review_score": 0.8,
                "environment_cluster": 1,
                "IoU_reference_group": 0,
                "raw_error_task_mean": [0.82, 1.07, -0.04],
                "quality_latent_sd": 0.1,
                "interval90_lower": 0.11,
                "interval90_upper": 0.64,
            },
            "acquisition": {"pending_audit_labels": 1, "information_gain_nats": 0.29},
        }
        self.status = {
            "recording": False,
            "joint_review_display": True,
            "quality_columns": 22,
            "source_age_seconds": 0.18,
            "recording_entry_score": 0.6605,
            "recording_exit_score": 0.59445,
        }

    def hud(self, debug=False, mode="live_rgb", points=(), now=10.2):
        data = render_hud(
            self.source,
            self.response,
            self.status,
            mode,
            points=points,
            now=now,
            debug=debug,
        )
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def test_actual_storage_takes_priority_over_inference(self):
        self.assertEqual(recording_state(self.status, True)[0], "MONITORING")
        self.status.update(predicted_failure_episode_active=True)
        self.assertEqual(recording_state(self.status, True)[0], "WAITING TO WRITE")
        self.status.update(recording=True)
        self.assertEqual(recording_state(self.status, True)[0], "REC / REVIEW")
        self.status.update(predicted_failure_episode_active=False)
        self.assertEqual(recording_state(self.status, False)[0], "REC / POST-ROLL")
        self.status.update(recording_purposes=[AUDIT])
        self.assertEqual(recording_state(self.status, True)[0], "REC / GT AUDIT")
        self.status.update(recording_blocked_reason="low_disk")
        self.assertEqual(recording_state(self.status, True)[0], "WRITE BLOCKED")

    def test_mixed_reference_and_ood(self):
        self.assertEqual(appearance(self.response["prediction"]), "DARK  C1 / G0")
        self.assertIn("MIXED", appearance({"environment_cluster": 2}))
        self.assertIn(
            "OOD", appearance({"environment_cluster": 1, "environment_ood": True})
        )

    def test_mask_supports_five_classes_and_rejects_invalid_data(self):
        self.assertIsNotNone(decode_mask(png(np.full((360, 640), 4, np.uint8))))
        self.assertIsNone(decode_mask(png(np.full((360, 640), 5, np.uint8))))
        self.assertIsNone(decode_mask("bad-png"))
        self.assertIsNone(decode_mask(png(np.ones((12, 16), np.uint8))))

    def test_diagnostics_leave_camera_and_decision_intact(self):
        main, debug = self.hud(), self.hud(True)
        self.assertEqual(main.shape, (720, 1280, 3))
        np.testing.assert_array_equal(main[:304], debug[:304])
        np.testing.assert_array_equal(main[:, 0:864], debug[:, 0:864])
        self.assertGreater(int(main[440, 1120].min()), 220)
        self.assertLess(int(debug[440, 1120].min()), 130)
        self.assertTrue(np.allclose(main[350, 500], 120, atol=3))

    def test_stale_camera_and_prediction_are_independent(self):
        self.status["source_age_seconds"] = 2.1
        stale = self.hud()
        self.assertTrue(np.allclose(stale[350, 500], 120, atol=3))
        self.assertLess(int(self.hud(mode="paired_prediction")[350, 500].max()), 60)
        self.assertLess(int(self.hud(now=13.0)[350, 500].max()), 60)
        self.response["prediction"]["estimated_iou"] = 0.98
        self.response["marking_class_mask_png"] = None
        np.testing.assert_array_equal(stale, self.hud())

    def test_plot_uses_time_and_breaks_during_missing_input(self):
        blank = self.hud(now=20)
        old = self.hud(points=[(4.9, 0.3, 0.7)], now=20)
        np.testing.assert_array_equal(blank, old)
        view = self.hud(
            points=[(8, 0.9, 0.7), (9, 0.9, 0.7), (15, 0.9, 0.7), (16, 0.9, 0.7)],
            now=20,
        )
        np.testing.assert_array_equal(view[610:675, 320:520], blank[610:675, 320:520])
        self.assertGreater(
            int(
                np.abs(
                    view[610:675, 220:270].astype(float) - blank[610:675, 220:270]
                ).sum()
            ),
            5000,
        )
