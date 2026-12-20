"""B2 scoring and replay are keyed to the source, independent of the arrival timer."""

from pathlib import Path
import hashlib
import threading
from unittest.mock import patch
import json
import unittest
import tempfile

from quality_estimation.camera_udp import utc
from quality_estimation.event_monitor import EventOnlyMonitor


class ScoredTest(unittest.TestCase):
    queue_bytes = 0

    def setup_monitor(self, limit=10000000):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        ids = dict(
            perception_checkpoint_sha256="a" * 64, bundle_manifest_sha256="b" * 64
        )
        context = dict(
            perception_identity=dict(checkpoint_sha256="a" * 64),
            bundle_manifest_sha256="b" * 64,
        )
        policy = dict(
            version="review-recording-policy-1",
            entry_score=0.7305,
            exit_score=0.65745,
            continuous_failure_recording=True,
            consecutive_frames=2,
            exit_consecutive_frames=3,
            cooldown_seconds=0,
            **ids,
        )
        audit = dict(enabled=False, information_gain_threshold_nats=0.1, **ids)
        self.core = EventOnlyMonitor(
            Path(temp.name) / "session",
            context,
            policy,
            audit,
            dict(mode="conditional_iou"),
            capture_scored=True,
            writer_queue_bytes=self.queue_bytes,
            minimum_free_bytes=0,
            maximum_bytes=limit,
        )
        self.addCleanup(self.core.close)
        return self.core

    def observe(self, i):
        self.core.observe(
            bytes([i % 256]) * 100, dict(received_utc=utc(), sequence=i), i / 20
        )
        return self.core.latest_frame()

    def score(self, src, value, at=None):
        result = dict(
            source_id=src["source_id"],
            perception_identity=self.core.identity,
            bundle_manifest_sha256=self.core.bundle,
            rgb_sha256=hashlib.sha256(src["data"]).hexdigest(),
            prediction=dict(
                estimated_iou=0.57,
                quality_predictive_scale=0.1,
                interval90_lower=0.4,
                interval90_upper=0.8,
                review_score=value,
                error_task_scores=[value, 0.0, 0.0],
            ),
            acquisition=dict(information_gain_nats=0.1),
        )
        return self.core.accept(
            result, src, src["elapsed"] + 0.02 if at is None else at
        )

    def done(self):
        self.core.close()
        result = []
        for f in sorted(self.core.output.glob("archive/events/*/frames.jsonl")):
            frames = [json.loads(t) for t in f.read_text().splitlines()]
            seq = [r["sequence"] for r in frames]
            self.assertEqual(seq, sorted(set(seq)))
            for r in frames:
                self.assertEqual(
                    (f.parent / r["image"]).read_bytes(),
                    bytes([r["sequence"] % 256]) * 100,
                )
                self.assertEqual(
                    r["scored"], "estimated_iou" in r and "review_score" in r
                )
            for event in json.loads((f.parent / "clip.json").read_text())["triggers"]:
                self.assertIn(event["sample_id"], [r["source_id"] for r in frames])
            result.append(frames)
        return result

    def test_aligned_sources_and_exact_high_neighborhood(self):
        c = self.setup_monitor()
        for i in range(80):
            src = self.observe(i)
            if i % 2 == 0:
                self.score(src, 0.7305 if i in (30, 32) else 0.0)
        self.assertEqual(c.scored, 40)
        self.assertEqual(c.status()["review_decisions"], 40)
        self.assertEqual(c.status()["recording_entry_score"], 0.7305)
        (frames,) = self.done()
        self.assertEqual(
            {r["sequence"] for r in frames if r["scored"]}, set(range(0, 80, 2))
        )
        self.assertEqual(
            {r["sequence"] for r in frames if not r["scored"]}, set(range(25, 38, 2))
        )

    def test_delayed_score_can_mark_already_written_frame(self):
        self.setup_monitor()
        self.score(self.observe(0), 1)
        self.score(self.observe(2), 1)
        late = self.observe(4)
        for i in range(5, 11):
            self.observe(i)
        self.score(late, 0.99, 0.51)
        (frames,) = self.done()
        self.assertTrue(next(r for r in frames if r["sequence"] == 4)["scored"])
        self.assertIn(9, [r["sequence"] for r in frames])
        self.assertNotIn(10, [r["sequence"] for r in frames])

    def test_late_result_can_backfill_a_finished_clip_only_to_its_end(self):
        c = self.setup_monitor()
        for i in (0, 2, 4, 6, 8):
            self.score(self.observe(i), 1 if i < 4 else 0)
        until = c.recorder.active["until"]
        for i in range(195, 211):
            src = self.observe(i)
            if i == 206:
                late = src
        self.assertIsNone(c.recorder.active)
        self.score(late, 0.95, 10.55)
        (frames,) = self.done()
        self.assertIn(205, [r["sequence"] for r in frames])
        self.assertLessEqual(max(r["receiver_elapsed_seconds"] for r in frames), until)

    def test_prebuffer_and_rolling_clips(self):
        c = self.setup_monitor()
        for i in range(780):
            # Simulated time advances 39 s in a few milliseconds. Drain once
            # per simulated second to exercise rollover without saturation.
            if c.queued and i % 20 == 0:
                c.recorder.flush()
            src = self.observe(i)
            if i % 2 == 0:
                self.score(src, 0.95 if i >= 140 else 0)
        self.assertGreater(c.continuations, 0)
        a, b = self.done()
        self.assertGreaterEqual(a[0]["receiver_elapsed_seconds"], 7.12 - 5)
        self.assertLessEqual(
            a[-1]["receiver_elapsed_seconds"] - a[0]["receiver_elapsed_seconds"], 30
        )
        self.assertTrue(b)

    def test_bad_or_duplicate_result_cannot_trigger(self):
        c = self.setup_monitor()
        src = self.observe(1)
        self.score(src, 0.95)
        with self.assertRaises(ValueError):
            self.score(src, 0.95)
        self.score(self.observe(2), 0.95, 3)
        self.assertEqual(c.scored, 1)
        self.assertEqual(c.stale, 1)
        self.assertFalse(self.done())
        self.assertFalse(list(c.output.rglob("*.jpg")))

    def test_quota_cannot_confirm_missing_anchor(self):
        c = self.setup_monitor(100)
        self.score(self.observe(0), 1)
        evt = self.score(self.observe(2), 1)
        self.assertFalse(evt["accepted"])
        self.assertIsNone(c.next_label_commit())
        self.assertEqual(c.recorder.stopped_reason, "event_byte_limit")
        self.done()

    def test_quota_after_anchor_preserves_confirmation(self):
        c = self.setup_monitor(300)
        self.score(self.observe(0), 1)
        self.observe(1)
        anchor = self.observe(2)
        self.observe(3)
        evt = self.score(anchor, 1, 0.18)
        self.assertTrue(evt["accepted"])
        if c.queued:
            c.recorder.flush()
        self.assertEqual(c.next_label_commit()["source_id"], anchor["source_id"])
        self.assertEqual(c.recorder.stopped_reason, "event_byte_limit")
        (frames,) = self.done()
        self.assertEqual(frames[-1]["sequence"], 2)

    def test_profile_matches_live_camera(self):
        p = Path(__file__).resolve().parents[1] / "config/morai/b2_camera20.json"
        (cam,) = json.loads(p.read_text())["cameraList"]
        cc = cam["cc"]
        self.assertEqual(
            (cc["commType"], cc["sensorPeriod"], cc["compressedRatio"]), (3, 0.05, 90)
        )
        self.assertEqual(cc["rosConfig"]["Topic"], "/image_jpeg/compressed")
        self.assertEqual(cc["rosConfig"]["frameID"], "Camera-1")


class QueuedTest(ScoredTest):
    # Run the same membership, late-result, 30 s and quota tests in both modes.
    queue_bytes = 1024**2

    def block_writer(self, recorder):
        entered, release = threading.Event(), threading.Event()
        original = recorder._save

        def slow(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return original(*args)

        recorder._save = slow
        self.addCleanup(release.set)
        return entered, release

    def test_inflight_images_count_and_commit_waits_for_journal(self):
        c = self.setup_monitor()
        entered, release = self.block_writer(c.recorder)
        self.score(self.observe(0), 1)
        key = self.score(self.observe(2), 1)["source_id"]
        self.assertTrue(entered.wait(2))
        self.assertEqual(c.status()["writer_pending_bytes"], 200)
        self.assertIsNone(c.next_label_commit())
        self.assertEqual((c.output / "review/predictions.jsonl").stat().st_size, 0)
        self.observe(3)
        release.set()
        c.recorder.flush()
        self.assertEqual(c.next_label_commit()["source_id"], key)
        saved = json.loads((c.output / "review/predictions.jsonl").read_text())
        self.assertEqual(saved["source"]["source_id"], key)
        self.assertEqual(len(list(c.output.rglob("*.jpg"))), 3)
        self.done()
        self.assertEqual(c.status()["writer_pending_jobs"], 0)

    def test_saturation_does_not_drop_an_accepted_job_or_ack_missing_trigger(self):
        self.queue_bytes = 100
        c = self.setup_monitor()
        entered, release = self.block_writer(c.recorder)
        self.score(self.observe(0), 1)
        self.assertFalse(self.score(self.observe(2), 1)["accepted"])
        self.assertTrue(entered.wait(2))
        self.assertEqual(c.recorder.stopped_reason, "writer_queue_limit")
        self.assertEqual(c.status()["writer_peak_bytes"], 100)
        release.set()
        (frames,) = self.done()
        self.assertEqual([r["sequence"] for r in frames], [0])
        self.assertIsNone(c.next_label_commit())
        self.assertEqual(c.status()["writer_pending_bytes"], 0)

    def test_disk_reserve_includes_next_image(self):
        c = self.setup_monitor()
        c.recorder.min_free = 500
        with patch("quality_estimation.queued_recording.shutil.disk_usage") as usage:
            usage.return_value.free = 550
            self.score(self.observe(0), 1)
            self.score(self.observe(2), 1)
            c.recorder.flush()
        self.done()
        self.assertIsNone(c.next_label_commit())
        self.assertFalse(list(c.output.rglob("*.jpg")))
        self.assertEqual(c.status()["writer_error"], "low_disk")

    def test_failure_to_write_selection_journal_never_publishes_commit(self):
        c = self.setup_monitor()
        with patch.object(c.anchors, "write", side_effect=OSError("disk unavailable")):
            self.score(self.observe(0), 1)
            self.score(self.observe(2), 1)
            c.recorder.flush()
        self.assertIsNone(c.next_label_commit())
        self.assertEqual(c.status()["writer_error"], "writer_OSError")
        c.close()
        self.assertEqual(c.status()["writer_pending_jobs"], 0)

    def test_failed_anchor_is_absent_from_sealed_clip(self):
        c = self.setup_monitor()
        save = c.recorder._save

        def fail_second(path, data, row):
            if row["sequence"] == 2:
                raise OSError("write failed")
            save(path, data, row)

        c.recorder._save = fail_second
        self.score(self.observe(0), 1)
        self.score(self.observe(2), 1)
        (frames,) = self.done()
        self.assertEqual([r["sequence"] for r in frames], [0])
        self.assertIsNone(c.next_label_commit())
        self.assertEqual(c.status()["recording_blocked_reason"], "writer_OSError")

    def test_job_count_is_bounded_even_for_tiny_frames(self):
        c = self.setup_monitor()
        entered, release = self.block_writer(c.recorder)
        self.score(self.observe(0), 1)
        self.score(self.observe(2), 1)
        self.assertTrue(entered.wait(2))
        for i in range(3, 780):
            self.score(self.observe(i), 1)
        self.assertEqual(c.recorder.stopped_reason, "writer_queue_limit")
        self.assertLessEqual(c.status()["writer_peak_jobs"], c.recorder.max_jobs)
        self.assertGreaterEqual(
            c.status()["writer_peak_jobs"],
            c.recorder.max_jobs - c.recorder.control_slots,
        )
        release.set()
        (frames,) = self.done()
        self.assertIn(
            c.next_label_commit()["source_id"], {row["source_id"] for row in frames}
        )
        self.assertEqual(c.status()["writer_pending_jobs"], 0)
