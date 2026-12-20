"""Termination, bounded reads and degraded camera cadence without ROS or GPU."""

import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

scripts = Path(__file__).resolve().parents[1] / "scripts/experiments/b2_drive"
with patch.object(sys, "path", [str(scripts), *sys.path]):
    from b2_cadence import Cadence, CameraRate
    from streams import packets, pipe


class CameraRateTest(unittest.TestCase):
    def test_degrade_pause_and_restart_without_stale_rate(self):
        rate = CameraRate()
        at = 0
        for hz in [20, 10, 16, 20]:
            for _ in range(21):
                at += 1 / hz
                rate.observe(at)
            self.assertEqual(rate.slow, hz in (10, 16))
            self.assertAlmostEqual(rate.status(at)["recent_camera_hz"], hz)
        self.assertEqual(rate.transitions, 2)
        self.assertEqual(rate.status(at + 0.31)["input_warning"], "camera_paused")
        rate.observe(at + 0.75)
        self.assertEqual(rate.resumes, 1)
        self.assertIsNone(rate.status(at + 0.75)["recent_camera_hz"])
        self.assertIsNone(rate.status(at + 0.75)["input_warning"])

    def test_slow_mode_skips_second_wait_but_preserves_clock(self):
        clock = Cadence(10)
        clock.submitted(0, 1, received_at=0)
        self.assertAlmostEqual(clock.next_time(0.05, 2, slow=True), 0.1)
        self.assertAlmostEqual(clock.next_time(0.05, 2, slow=False), 0.14)
        clock.submitted(0.15, 2, received_at=0.15)
        self.assertAlmostEqual(clock.next_time(0.20, 3, slow=True), 0.24)

    def test_fallback_followed_by_a_late_second_arrival(self):
        for gap in (0.003397, 0.015524):
            clock = Cadence(10)
            clock.submitted(0, 1, received_at=0)
            deadline = clock.next_time(0.04, 2)
            clock.submitted(deadline, 2, received_at=0.04)
            later = deadline + gap
            self.assertGreater(clock.next_time(later, 3), later)
            self.assertGreaterEqual(clock.next_time(later + 0.04, 4), deadline + 0.09)


class StreamTest(unittest.TestCase):
    def test_cleanup_failure_does_not_replace_an_existing_error(self):
        with patch("streams.subprocess.Popen") as spawn, patch("sys.stderr") as stderr:
            process = spawn.return_value
            process.communicate.side_effect = subprocess.TimeoutExpired("helper", 15)
            with self.assertRaisesRegex(RuntimeError, "first failure"):
                with pipe(["helper"]):
                    raise RuntimeError("first failure")
            process.communicate.assert_called_once_with(timeout=15)
            self.assertIn("pipe cleanup failed", stderr.write.call_args_list[0].args[0])
            with self.assertRaises(subprocess.TimeoutExpired):
                with pipe(["helper"]):
                    pass

    def test_child_may_finish_its_last_frame_after_eof(self):
        # The last write exceeds a pipe buffer. Waiting without draining would hang.
        code = (
            "import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x'*1048576)"
        )
        with pipe([sys.executable, "-c", code]) as proc:
            self.assertIsNone(proc.poll())
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdout.closed)

    def test_reader_can_stop_during_a_partial_jpeg(self):
        rd, wr = os.pipe()
        stop = threading.Event()
        with os.fdopen(rd, "rb") as inp, os.fdopen(wr, "wb", buffering=0) as out:
            out.write(b"[30000,4,123,5,1.2]\nstart")
            t = threading.Timer(0.03, stop.set)
            t.start()
            self.addCleanup(t.join)
            self.assertEqual(list(packets(inp, stop)), [])

    def test_consecutive_headers_and_incomplete_payload(self):
        rd, wr = os.pipe()
        stop = threading.Event()
        header = (json.dumps([3, 0, 123, 4, 1.5]) + "\n").encode()
        with os.fdopen(rd, "rb") as inp:
            with os.fdopen(wr, "wb") as out:
                out.write(header + b"abc" + header + b"xyz" + header + b"g")
            items = packets(inp, stop)
            self.assertEqual(next(items)[0], b"abc")
            self.assertEqual(next(items)[0], b"xyz")
            with self.assertRaises(EOFError):
                next(items)


class DegradationTest(unittest.TestCase):
    def test_one_long_gap_does_not_switch_but_two_do(self):
        rate = CameraRate()
        for n in range(15):
            rate.observe(n * 0.05)
        rate.observe(0.8)
        self.assertFalse(rate.slow)
        rate.observe(0.90)
        self.assertTrue(rate.slow)
        self.assertEqual(rate.status(0.91)["input_warning"], "low_camera_rate")
        for n in range(1, 12):
            rate.observe(0.90 + n * 0.05)
        self.assertFalse(rate.slow)
        self.assertEqual(rate.transitions, 2)
