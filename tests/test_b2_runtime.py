"""B2 compact measurements, receipt lifetime and single-frame fallback."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from quality_estimation.compact_environment import RAW_COLUMNS
from quality_estimation.gp22_features import COLUMNS
from quality_estimation.selected_region_features import extract_selected_features
from quality_estimation.spatial_features import SpatialProfile

scripts = Path(__file__).resolve().parents[1] / "scripts/experiments/b2_drive"
with patch.object(sys, "path", [str(scripts), *sys.path]):
    from b2_features import B2Appearance, B2Features
    from b2_runtime import GraphPerception, ReceiptWindow


class AppearanceTest(unittest.TestCase):
    def test_exact_environment_columns(self):
        profile = SpatialProfile.load()
        compact = B2Appearance(profile)
        self.assertEqual(compact.columns, RAW_COLUMNS)
        rng = np.random.default_rng(907)
        shape = (720, 1280, 3)
        for rgb in (
            np.full(shape, 39, np.uint8),
            np.full(shape, 40, np.uint8),
            np.full(shape, (255, 0, 4), np.uint8),
            rng.integers(0, 256, size=shape, dtype=np.uint8),
            rng.integers(0, 256, size=shape, dtype=np.uint8)[:, ::-1],
        ):
            ref = extract_selected_features(rgb, None, profile, RAW_COLUMNS)
            self.assertEqual(ref.tobytes(), compact(rgb).tobytes())

    def test_input_and_column_guards(self):
        profile = SpatialProfile.load()
        with self.assertRaises(ValueError):
            B2Appearance(profile)(np.zeros((360, 640, 3), np.uint8))
        with self.assertRaises(ValueError):
            B2Features(profile, COLUMNS + RAW_COLUMNS[::-1], "cpu")


class ReceiptWindowTest(unittest.TestCase):
    def test_never_use_a_different_session_frame_or_a_duplicate(self):
        model = SimpleNamespace(pending={})
        stored = []

        def commit(key, session):
            stored.append(model.pending[session, key])
            return dict(recorded_anchor_committed=True)

        model.commit = commit
        window = ReceiptWindow()
        for i in range(513):
            model.pending["session", str(i)] = i
            window.remember(model, str(i), "session")
        self.assertEqual(len(window.vectors), 512)
        for key, session in (("0", "session"), ("1", "other")):
            self.assertFalse(
                window.confirm(model, key, session)["recorded_anchor_committed"]
            )
        self.assertTrue(
            window.confirm(model, "1", "session")["recorded_anchor_committed"]
        )
        self.assertFalse(
            window.confirm(model, "1", "session")["recorded_anchor_committed"]
        )
        self.assertTrue(
            window.confirm(model, "512", "session")["recorded_anchor_committed"]
        )
        self.assertEqual(stored, [1, 512])
        self.assertFalse(model.pending)

    def test_failed_confirmation_leaves_original_available(self):
        model = SimpleNamespace(
            pending={("s", "id"): 7}, commit=Mock(side_effect=ValueError)
        )
        window = ReceiptWindow()
        window.remember(model, "id", "s")
        with self.assertRaises(ValueError):
            window.confirm(model, "id", "s")
        self.assertEqual(window.vectors["s", "id"], 7)
        self.assertFalse(model.pending)


class GraphTest(unittest.TestCase):
    def test_unsupported_graph_uses_original_network_for_entire_session(self):
        network = Mock(side_effect=["a", "b"])
        model = GraphPerception(network)
        with patch.object(
            model, "_capture", side_effect=RuntimeError("unsupported")
        ) as attempt:
            with patch("sys.stderr"):
                self.assertEqual(model("first"), "a")
            self.assertEqual(model("next"), "b")
            attempt.assert_called_once()
        self.assertTrue(model.disabled)

    def test_replay_refreshes_input_and_checks_shape(self):
        model = GraphPerception(Mock())
        model.graph = Mock()
        model.buffer = Mock(shape=(1, 3, 384, 640), dtype="float32", device="cuda")
        model.output = ("drive", "mark")
        image = SimpleNamespace(
            shape=model.buffer.shape, dtype="float32", device="cuda"
        )
        self.assertEqual(model(image), model.output)
        model.buffer.copy_.assert_called_once_with(image)
        image.shape = (8, 3, 384, 640)
        with self.assertRaises(ValueError):
            model(image)
        model.graph.replay.assert_called_once()
