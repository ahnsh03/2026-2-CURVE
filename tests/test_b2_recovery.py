"""B2 master recovery and read-only, receipt-based review after an interruption."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

scripts = Path(__file__).resolve().parents[1] / "scripts/experiments/b2_drive"
with patch.object(sys, "path", [str(scripts), *sys.path]):
    from ros_camera import TOPIC, registration_missing
    from recover_review import recover


class RecoveryTest(unittest.TestCase):
    def test_resubscribe_only_when_missing_from_a_responding_master(self):
        master = Mock()
        for names, missing in [(["/other"], True), (["/camera"], False)]:
            master.getSystemState.return_value = 1, "OK", [[], [(TOPIC, names)], []]
            self.assertEqual(registration_missing(master, "/camera"), missing)
        master.getSystemState.return_value = -1, "not ready", None
        self.assertFalse(registration_missing(master, "/camera"))
        master.getSystemState.side_effect = ConnectionRefusedError()
        self.assertFalse(registration_missing(master, "/camera"))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.destination = Path(temp.name) / "copy"
        self.source = Path(temp.name) / "session"
        self.root = self.source / "archive/events"
        self.root.mkdir(parents=True)

    def episode(self, number):
        folder = self.root / f"episode_{number:05d}"
        folder.mkdir()
        data = b"original"
        sha = hashlib.sha256(data).hexdigest()
        name = "frame_000001.jpg"
        (folder / name).write_bytes(data)
        row = dict(
            source_id="unique",
            sha256=sha,
            bytes=len(data),
            receiver_elapsed_seconds=0.4,
            image=name,
            estimated_iou=0.5,
            review_score=0.9,
        )
        clip = dict(
            version="rgb-review-clip-1",
            frames=1,
            original_jpeg_bytes=len(data),
            triggers=[dict(sample_id="unique", metadata=dict(source_rgb_sha256=sha))],
        )
        (folder / "frames.jsonl").write_text(json.dumps(row) + "\n")
        (folder / "clip.json").write_text(json.dumps(clip))
        return folder

    def test_keep_only_verified_clips(self):
        good = self.episode(1)
        (self.episode(2) / "clip.json").unlink()
        (self.episode(3) / "frame_000001.jpg").write_bytes(b"tampered")
        (self.episode(4) / "frames.jsonl").write_text("{")
        (self.episode(5) / "clip.json").write_text("{}")
        (self.root / "episode_00006").symlink_to(good, target_is_directory=True)
        anchor = self.episode(7) / "clip.json"
        anchor.write_text(anchor.read_text().replace("unique", "unknown"))
        receipt = recover(self.source, self.destination)
        self.assertEqual(receipt["copied"], {good.name: 1})
        self.assertEqual(len(receipt["skipped"]), 6)
        self.assertTrue((self.root / "episode_00002/frame_000001.jpg").is_file())
        out = self.destination / "archive/events"
        self.assertEqual(list(out.glob("episode_*")), [out / good.name])
        self.assertIn("frame_000001.jpg", (out / "review.html").read_text())
        self.assertFalse((self.destination / "review").exists())
        self.assertFalse((self.root / "review.html").exists())

    def test_no_writes_in_source_or_existing_destination(self):
        with self.assertRaises(ValueError):
            recover(self.source, self.source / "out")
        self.destination.mkdir()
        with self.assertRaises(FileExistsError):
            recover(self.source, self.destination)
        self.assertEqual(list(self.destination.iterdir()), [])
