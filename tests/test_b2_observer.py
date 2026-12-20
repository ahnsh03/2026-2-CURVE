"""B2 research paths can be checked without a GPU, running ROS or camera."""

import json
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

script = Path(__file__).resolve().parents[1] / "scripts/experiments/b2_drive"
with patch.object(sys, "path", [str(script), *sys.path]):
    import monitor
    from b2_review_page import export_review
    from streams import replay


class ObserverTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_session_age_includes_transport_and_distinguishes_storage(self):
        unit = monitor.Observer.__new__(monitor.Observer)
        unit.core = SimpleNamespace(
            lock=threading.RLock(),
            started=10,
            prediction_source=None,
            recorder=SimpleNamespace(stopped_reason=None),
        )
        self.assertIsNone(unit.health()["source_age_seconds"])
        self.assertFalse(unit.health()["score_delayed"])
        unit.core.prediction_source = dict(elapsed=1, metadata=dict(transport_s=0.125))
        with patch.object(monitor.time, "monotonic", return_value=11.125):
            self.assertEqual(unit.health()["source_age_seconds"], 0.25)
            self.assertFalse(unit.health()["score_delayed"])
        unit.core.recorder.stopped_reason = "low_disk"
        with patch.object(monitor.time, "monotonic", return_value=11.126):
            status = unit.health()
            self.assertTrue(status["score_delayed"])
            self.assertEqual(status["recording_blocked_reason"], "low_disk")

    def test_render_skips_diagnostics_but_state_preserves_them(self):
        model = SimpleNamespace(
            context=dict(recording_policy={}, exploration_policy={}, review_policy={})
        )
        with patch.object(monitor, "EventOnlyMonitor") as core:
            core.return_value = SimpleNamespace(
                lock=threading.RLock(),
                started=0,
                status=dict,
                trend=[],
                scored=0,
                prediction_source=None,
                last_prediction=None,
                recorder=SimpleNamespace(stopped_reason=None),
            )
            unit = monitor.Observer(model, self.root)
        unit.times["call"].append(0.031)
        with patch.object(
            monitor, "percentile", wraps=monitor.percentile
        ) as percentile:
            with patch.object(monitor.lane_hud, "render_lane_hud") as render:
                unit.render()
                self.assertNotIn("p95_ms", render.call_args.args[2])
            percentile.assert_not_called()
            state = unit.snapshot()[2]
            self.assertEqual(state["p95_ms"]["call"], 31)
            self.assertEqual(state["score_delay_limit_seconds"], 0.25)

    def test_multipart_frame_complete_without_a_second_render(self):
        stop = threading.Event()
        modes = []

        def render(debug):
            modes.append(debug)
            stop.set()
            return b"single image"

        unit = SimpleNamespace(
            stop=stop,
            display=threading.Condition(),
            core=SimpleNamespace(scored=1),
            render=render,
        )
        with ThreadingHTTPServer(("127.0.0.1", 0), monitor.handler(unit)) as server:
            server.timeout = 3
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            client = HTTPConnection(*server.server_address, timeout=3)
            try:
                client.request("GET", "/debug.mjpg")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                header = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                self.assertEqual(response.read(), header + b"single image\r\n" + header)
                self.assertEqual(modes, [True])
            finally:
                client.close()
                thread.join(4)

    def test_plain_replay_uses_unique_sequences_in_filename_order(self):
        for name, data in [("002.jpeg", b"b"), ("001.jpg", b"a"), ("file.txt", b"c")]:
            (self.root / name).write_bytes(data)
        items = list(replay(self.root, threading.Event()))
        self.assertEqual(
            [(b, m["ros_header_seq"]) for b, m, _ in items], [(b"a", 0), (b"b", 1)]
        )
        self.assertEqual(
            (monitor.CAMERA_HZ, monitor.SCORE_HZ, monitor.HUD_HZ), (20, 10, 10)
        )

    def test_offline_review_includes_extra_frames_without_a_score(self):
        ep = self.root / "archive/events/episode_00001"
        ep.mkdir(parents=True)
        empty = export_review(self.root).read_text()
        self.assertIn("const clips=[]", empty)
        clip = dict(triggers=[dict(sample_id="A")], frames=2)
        (ep / "clip.json").write_text(json.dumps(clip))
        scored = dict(
            image="frame_000000.jpg",
            source_id="A",
            receiver_elapsed_seconds=1,
            estimated_iou=0.5,
            review_score=0.8,
        )
        extra = dict(
            image="frame_000001.jpg", source_id="B", receiver_elapsed_seconds=1.05
        )

        def write_frames():
            (ep / "frames.jsonl").write_text(
                json.dumps(scored) + "\n" + json.dumps(extra) + "\n"
            )

        write_frames()
        page = export_review(self.root).read_text()
        (frames,) = json.JSONDecoder().raw_decode(page.split("const clips=")[1])[0]
        self.assertEqual(frames[0][1:], [1, 0.5, 0.8, True])
        self.assertEqual(frames[1][1:], [1.05, None, None, False])
        extra["image"] = "../tmp.jpg"
        write_frames()
        with self.assertRaises(ValueError):
            export_review(self.root)
