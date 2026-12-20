"""B2 research observer. Run from the repository root, no vehicle control."""

from pathlib import Path
import argparse
import json
import math
import signal
import sys
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from quality_estimation.camera_udp import atomic_json, jpeg_size
from quality_estimation.event_monitor import EventOnlyMonitor
from quality_estimation import lane_hud
from streams import (
    CAMERA_HZ,
    HUD_HZ,
    SCORE_HZ,
    HERE,
    INPUT_TTL,
    ROOT,
    Worker,
    pipe,
    replay,
    camera,
)
from b2_review_page import export_review
from b2_cadence import Cadence, CameraRate


DEFAULT_CADENCE = "arrival"
WRITER_BYTES = 64 * 1024**2


def percentile(values):
    return (
        round(1000 * sorted(values)[math.ceil(0.95 * len(values)) - 1], 3)
        if values
        else None
    )


class Observer:
    def __init__(
        self,
        model,
        output,
        audit=False,
        cadence=DEFAULT_CADENCE,
        writer_bytes=WRITER_BYTES,
    ):
        self.model = model
        self.cadence = cadence
        self.rate = CameraRate()
        ctx = model.context
        self.core = EventOnlyMonitor(
            output,
            ctx,
            ctx["recording_policy"],
            ctx["exploration_policy"],
            ctx["review_policy"],
            enable_gt_audit=audit,
            capture_scored=True,
            writer_queue_bytes=writer_bytes,
        )
        self.stop = threading.Event()
        self.done = threading.Event()
        self.ready = threading.Event()
        self.display = threading.Condition()
        self.errors = []
        self.old = 0
        self.invalid = 0
        self.failed_commits = 0
        self.times = {
            k: deque(maxlen=4096)
            for k in ("service", "call", "score_age", "hud", "render_age")
        }
        self.first_score = None
        self.last_score = None
        self.first = None
        self.last = None
        self.calls = 0

    def ingest(self, source):
        try:
            for data, metadata, delay in source:
                if self.stop.is_set():
                    break
                now = time.monotonic() - self.core.started
                try:
                    valid = len(data) <= 2 * 1024**2 and jpeg_size(data) == (1280, 720)
                except ValueError:
                    valid = False
                if not valid:
                    self.invalid += 1
                    continue
                with self.core.lock:
                    if self.first is None:
                        self.first = now
                    self.last = now
                    self.rate.observe(now)
                    self.core.received_callbacks += 1
                    self.core.observe(data, dict(metadata, transport_s=delay), now)
                self.ready.set()
        except Exception as e:
            self.errors.append(e)
        finally:
            # Release the camera from the reader thread, even if the loop
            # stopped immediately after a yield and run() still owns source.
            try:
                if hasattr(source, "close"):
                    source.close()
            except Exception as e:
                self.errors.append(e)
            self.done.set()
            self.ready.set()

    def snapshot(self):
        with self.core.lock:
            c = self.core
            status = c.status()
            age = status["source_age_seconds"]
            if age is not None:
                status["source_age_seconds"] = (
                    age + c.prediction_source["metadata"]["transport_s"]
                )
            period = (self.last - self.first) if self.first is not None else 0
            status.update(
                **self.rate.status(time.monotonic() - c.started),
                cadence=self.cadence,
                target_camera_hz=CAMERA_HZ,
                target_inference_hz=SCORE_HZ,
                target_review_hz=SCORE_HZ,
                target_hud_hz=HUD_HZ,
                expired_inputs=self.old,
                invalid_inputs=self.invalid,
                measured_camera_hz=(c.received - 1) / period if period else None,
                measured_inference_hz=(
                    (c.scored - 1) / (self.last_score - self.first_score)
                    if c.scored > 1
                    and self.last_score is not None
                    and self.last_score > self.first_score
                    else None
                ),
                observed_input_seconds=period,
                scoring_requests=self.calls,
                failed_acquisition_commits=self.failed_commits,
                p95_ms={k: percentile(list(v)) for k, v in self.times.items()},
            )
            if self.stop.is_set():
                # Shutdown time includes draining pending writes, not a live outage.
                status["input_warning"] = None
                status["recent_camera_hz"] = None
            return (
                c.prediction_source,
                c.last_prediction,
                status,
                tuple(c.trend),
                time.monotonic() - c.started,
            )

    def render(self, debug=False):
        source, response, status, points, clock = self.snapshot()
        t = time.monotonic()
        data = lane_hud.render_lane_hud(
            source,
            response,
            status,
            "paired_prediction",
            points=points,
            now=clock,
            debug=debug,
        )
        elapsed = time.monotonic() - t
        with self.core.lock:
            self.times["hud"].append(elapsed)
            if source:
                self.times["render_age"].append(status["source_age_seconds"] + elapsed)
        return data

    def commit_recordings(self):
        # tick() can open a continuation during a camera pause.
        while pending := self.core.next_label_commit():
            key = pending["source_id"]
            reply = self.model.request(key, self.core.output.name)
            failed = reply.get("recorded_anchor_committed") is not True
            self.core.label_commit_finished(key, reply, failed=failed)
            if failed:
                self.failed_commits += 1
                self.core.last_error = "acquisition_commit_failed"

    def score(self, deadline):
        c = self.core
        last = None
        tick = None
        arrivals = Cadence(SCORE_HZ) if self.cadence == "arrival" else None
        while not self.stop.is_set() and time.monotonic() < deadline:
            self.ready.clear()
            c.tick()
            self.commit_recordings()
            with c.lock:
                src = c.latest_frame()
                received = c.received
                slow = self.rate.slow
            if not src or src["source_id"] == last:
                if self.done.is_set():
                    break
                self.ready.wait(0.04)
                continue
            now = time.monotonic()
            if arrivals is not None:
                delay = arrivals.next_time(now, received, slow=slow) - now
                if delay > 0:
                    self.ready.wait(min(0.05, delay))
                    continue
            elif tick is not None and tick > now:
                self.stop.wait(min(0.05, tick - now))
                continue
            last = src["source_id"]
            age = now - c.started - src["elapsed"] + src["metadata"]["transport_s"]
            if age > INPUT_TTL:
                self.old += 1
                continue
            if arrivals is not None:
                arrivals.submitted(now, received)
            else:
                tick = max((tick or now) + 1 / SCORE_HZ, now + 0.90 / SCORE_HZ)
            self.calls += 1
            result = self.model.request(last, c.output.name, src["data"])
            end = time.monotonic()
            with c.lock:
                c.accept(result, src)
                accepted_at = time.monotonic()
                if c.prediction_source is src:
                    if self.first_score is None:
                        self.first_score = accepted_at
                    self.last_score = accepted_at
                    self.times["service"].append(result["service_seconds"])
                    self.times["call"].append(end - now)
                    self.times["score_age"].append(time.monotonic() - now + age)
            with self.display:
                self.display.notify_all()
            self.commit_recordings()
        if self.errors:
            raise self.errors[0]


def handler(observer):
    page = Path(lane_hud.__file__).with_name("lane_monitor.html").read_bytes()

    page = page.replace(b"<main>", b"<main data-buffer-view>", 1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/debug", "/state"):
                status = self.path == "/state"
                data = (
                    json.dumps(observer.snapshot()[2], allow_nan=False).encode()
                    if status
                    else page
                )
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "application/json" if status else "text/html; charset=utf-8",
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path in ("/debug.mjpg", "/stream.mjpg"):
                self.connection.settimeout(3)
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                serial = -1
                try:
                    # Chrome presents the preceding part after parsing the
                    # next headers. Use the multipart delimiter for length so
                    # these headers can travel with the completed JPEG.
                    header = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    self.wfile.write(header)
                    while not observer.stop.is_set():
                        with observer.display:
                            observer.display.wait_for(
                                lambda: observer.core.scored != serial
                                or observer.stop.is_set(),
                                timeout=2 / HUD_HZ,
                            )
                            serial = observer.core.scored
                        if observer.stop.is_set():
                            break
                        b = observer.render(self.path == "/debug.mjpg")
                        self.wfile.write(b + b"\r\n" + header)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
            else:
                self.send_error(404)

    return Handler


def run(args, model):
    name = "b2_" + uuid.uuid4().hex
    dest = args.output / name
    writer_bytes = 0 if args.sync_writes else WRITER_BYTES
    unit = Observer(model, dest, args.audit, args.cadence, writer_bytes)
    core = unit.core
    profile = dict(
        cadence=args.cadence,
        writer_queue_bytes=writer_bytes,
        input="replay" if args.replay else "ros",
        camera_hz=CAMERA_HZ,
        inference_hz=SCORE_HZ,
        review_hz=SCORE_HZ,
        display_hz=HUD_HZ,
        high_radius_ms=round(core.recorder.radius * 1000),
        score_threshold=core.failure_gate.threshold,
        source_clock="camera" if args.sync_clock else "receipt",
        pre_seconds=core.recorder.pre,
        post_seconds=core.recorder.post,
        maximum_seconds=core.recorder.max_clip,
    )
    config = dest / "archive/archive.json"
    atomic_json(
        config,
        dict(
            json.loads(config.read_text()),
            capture_hz=CAMERA_HZ,
            transport="jpeg_replay" if args.replay else "ros1_compressed_image",
            profile=profile,
        ),
    )
    atomic_json(dest / "observer_configuration.json", profile)
    if args.replay:
        atomic_json(dest / "CONTROLLED_FIXTURE.json", dict(source="JPEG timing replay"))
    src = (
        replay(args.replay, unit.stop)
        if args.replay
        else camera(args.ros_container, unit.stop, args.sync_clock)
    )
    reader = threading.Thread(target=unit.ingest, args=(src,), daemon=True)
    web = None
    try:
        web = ThreadingHTTPServer(("127.0.0.1", args.port), handler(unit))
        threading.Thread(target=web.serve_forever, daemon=True).start()
        print("B2 monitor http://127.0.0.1:%d/" % web.server_port, dest, flush=True)
        signal.signal(signal.SIGINT, lambda *_: unit.stop.set())
        signal.signal(signal.SIGTERM, lambda *_: unit.stop.set())
        reader.start()
        unit.score(time.monotonic() + args.seconds)
    except Exception as e:
        core.last_error = type(e).__name__
        raise
    finally:
        unit.stop.set()
        with unit.display:
            unit.display.notify_all()
        if reader.is_alive():
            reader.join(20)
            if reader.is_alive():
                unit.errors.append(TimeoutError("camera reader did not stop"))
        if web:
            web.shutdown()
            web.server_close()
        if unit.errors:
            core.last_error = type(unit.errors[0]).__name__
        try:
            if core.queued:
                core.recorder.flush()
                if sys.exc_info()[0] is None:
                    unit.commit_recordings()
        finally:
            core.close()
        status = unit.snapshot()[2]
        atomic_json(dest / "rates.json", status)
        print(
            "B2",
            status["scored_frames"],
            "predictions,",
            status["episodes"],
            "clips",
            flush=True,
        )
        print(export_review(dest), flush=True)
        if unit.errors and sys.exc_info()[0] is None:
            raise unit.errors[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="session parent directory outside Git",
    )
    p.add_argument("--replay", type=Path, help="ordered front JPEGs played at 20 Hz")
    p.add_argument("--ros-container", default="data-flywheel-monitor")
    p.add_argument(
        "--sync-clock",
        action="store_true",
        help="use only synchronized live camera header clocks",
    )
    p.add_argument(
        "--cadence",
        choices=("timer", "arrival"),
        default=DEFAULT_CADENCE,
        help="wait briefly for a second arrival (default) or sample the latest frame on a timer",
    )
    p.add_argument(
        "--sync-writes",
        action="store_true",
        help="use the original synchronous JPEG writer for comparisons",
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument("--seconds", type=float, default=14400)
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()
    if args.sync_clock and args.replay:
        p.error("replay does not use camera clocks")
    if not 0 < args.seconds <= 43200:
        p.error("invalid duration")
    cv2.setNumThreads(1)
    with pipe(["bash", str(HERE / "worker.sh")]) as proc:
        worker = Worker(proc)
        image = cv2.imread(str(ROOT / "models/examples/front.png"))
        jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        for i in range(3):
            worker.request("warm" + str(i), "startup", jpg, timeout=100)
        run(args, worker)


if __name__ == "__main__":
    main()
