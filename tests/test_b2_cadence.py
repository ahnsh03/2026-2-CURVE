"""B2 arrival scheduling and end-of-stream behaviour without ROS or a GPU."""

import sys
import threading
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

scripts = Path(__file__).resolve().parents[1] / "scripts/experiments/b2_drive"
with patch.object(sys, "path", [str(scripts), *sys.path]):
    import monitor
    from b2_cadence import Cadence


class CadenceTests(unittest.TestCase):
    def test_command_line_uses_arrivals_by_default_and_accepts_legacy_timer(self):
        for flags, expected in (([], "arrival"), (["--cadence", "timer"], "timer")):
            with (
                self.subTest(expected=expected),
                patch.object(sys, "argv", ["monitor.py", "--output", "unused", *flags]),
                patch.object(monitor, "pipe"),
                patch.object(monitor, "Worker"),
                patch.object(monitor, "cv2"),
                patch.object(monitor, "run") as run,
            ):
                monitor.main()
                self.assertEqual(run.call_args.args[0].cadence, expected)

    def test_ideal_camera_selects_every_second_arrival(self):
        clock = Cadence(10)
        selected = []
        for i in range(601):
            t = i / 20
            if clock.next_time(t, i + 1) <= t + 1e-10:
                selected.append(i)
                clock.submitted(t, i + 1, received_at=t)
        self.assertEqual(selected, list(range(0, 601, 2)))

    def test_second_arrival_can_advance_the_deadline(self):
        clock = Cadence(10)
        clock.submitted(0, 1, received_at=0)
        self.assertAlmostEqual(clock.next_time(0.06, 2), 0.150)
        self.assertAlmostEqual(clock.next_time(0.092, 3), 0.100)
        clock.submitted(0.114, 3, received_at=0.114)
        self.assertAlmostEqual(clock.next_time(0.16, 5), 0.204)
        self.assertAlmostEqual(clock.next_time(0.22, 4), 0.264)

    def test_first_slow_frame_is_eligible_before_replacement_even_after_waiting(self):
        # Real 20 -> 10 Hz transitions with different submission offsets.
        for gap, waiting in [(0.05, 0.0), (0.06, 0.043), (0.043, 0.033)]:
            with self.subTest(gap=gap, waiting=waiting):
                clock = Cadence(10)
                clock.submitted(waiting, 1, received_at=0)
                first = clock.next_time(gap, 2)
                self.assertAlmostEqual(first, gap + 0.09)
                self.assertGreaterEqual(first, waiting + 0.1)
                self.assertLess(first, gap + 0.1)
                clock.submitted(first, 2, received_at=gap)
                second = clock.next_time(gap + 0.1, 3)
                self.assertGreaterEqual(second + 1e-10, first + 0.09)
                self.assertLess(second, gap + 0.2)

    def test_short_burst_waits_for_the_next_image_without_moving_the_deadline(self):
        clock = Cadence(10)
        clock.submitted(0.02, 1, received_at=0)
        self.assertAlmostEqual(clock.next_time(0.03, 2), 0.13)
        self.assertAlmostEqual(clock.next_time(0.124, 3), 0.12)

    def test_late_calls_cannot_build_unbounded_credit(self):
        clock = Cadence(10)
        clock.submitted(0, 1, received_at=0)
        clock.submitted(0.198, 4, received_at=0.198)
        self.assertAlmostEqual(clock.next_time(0.24, 6), 0.288)
        clock.submitted(3.0, 60, received_at=3.0)
        self.assertAlmostEqual(clock.next_time(3.01, 62), 3.10)
        self.assertAlmostEqual(clock.next_time(3.01, 61), 3.13)

    def test_slow_camera_and_jitter_respect_rate_bound(self):
        clock = Cadence(10)
        prev = 0.0
        count = 1
        clock.submitted(prev, count, received_at=prev)
        for i in range(1, 1001):
            dt = (0.014, 0.022, 0.073, 0.15, 0.116)[i % 5]
            count += 1 if i % 4 == 0 else 2
            now = max(prev + dt, clock.next_time(prev + dt, count))
            self.assertGreaterEqual(now - prev + 1e-10, 0.09)
            self.assertGreaterEqual(now + 1e-9, i / 10)
            self.assertLessEqual(now - prev, 0.15 + 1e-10)
            clock.submitted(now, count, received_at=prev + dt)
            prev = now

    def test_unavailable_anchor_is_logged_and_next_confirmation_stays_in_order(self):
        unit = monitor.Observer.__new__(monitor.Observer)
        unit.failed_commits = 0
        unit.core = Mock(output=Path("session"))
        unit.core.next_label_commit.side_effect = [
            {"source_id": "expired"},
            {"source_id": "recent"},
            None,
        ]
        failed = dict(recorded_anchor_committed=False, reason="unavailable_source")
        ok = dict(recorded_anchor_committed=True)
        unit.model = Mock()
        unit.model.request.side_effect = [failed, ok]
        unit.commit_recordings()
        self.assertEqual(
            unit.model.request.call_args_list,
            [call("expired", "session"), call("recent", "session")],
        )
        self.assertEqual(
            unit.core.label_commit_finished.call_args_list,
            [call("expired", failed, failed=True), call("recent", ok, failed=False)],
        )
        self.assertEqual(unit.failed_commits, 1)
        self.assertEqual(unit.core.last_error, "acquisition_commit_failed")

    def test_score_uses_latest_unique_source_and_rechecks_ttl(self):
        # Sleep only until the next arrival, as threading.Event.wait() would.
        # The first frame after the pause is already expired in transport.
        for cadence in ("arrival", "timer"):
            with self.subTest(cadence=cadence):
                pending = deque(
                    [(0, 0), (0.04, 0), (0.112, 0), (0.35, 0.2), (0.48, 0), (0.53, 0)]
                )
                now = 0
                calls = []
                core = SimpleNamespace(
                    started=0,
                    lock=threading.RLock(),
                    received=0,
                    latest=None,
                    prediction_source=None,
                    output=Path("session"),
                    tick=lambda: None,
                    next_label_commit=lambda: None,
                    accept=lambda *args: None,
                )
                core.latest_frame = lambda: core.latest
                done = threading.Event()

                def wait(seconds):
                    nonlocal now
                    now += seconds
                    if pending and pending[0][0] <= now:
                        now, lag = pending.popleft()
                        core.received += 1
                        core.latest = dict(
                            source_id=str(core.received),
                            elapsed=now,
                            data=b"frame",
                            metadata={"transport_s": lag},
                        )
                        if not pending:
                            done.set()

                unit = monitor.Observer.__new__(monitor.Observer)
                unit.core = core
                unit.rate = monitor.CameraRate()
                unit.stop = SimpleNamespace(is_set=lambda: False, wait=wait)
                unit.ready = SimpleNamespace(clear=lambda: None, wait=wait)
                unit.done = done
                unit.cadence = cadence
                unit.errors = []
                unit.display = threading.Condition()
                unit.old = unit.calls = 0
                unit.model = SimpleNamespace(
                    request=lambda key, *args: calls.append((key, now))
                )
                with patch.object(
                    monitor, "time", SimpleNamespace(monotonic=lambda: now)
                ):
                    unit.score(1)
                self.assertEqual(unit.old, 1)
                self.assertEqual(unit.calls, len(calls))
                self.assertEqual(calls[-1][0], "6")
                self.assertEqual(len({k for k, _ in calls}), len(calls))
                self.assertNotIn("4", [k for k, _ in calls])
                if cadence == "arrival":
                    self.assertEqual([k for k, _ in calls], ["1", "3", "5", "6"])
                    self.assertAlmostEqual(calls[1][1], 0.112)
