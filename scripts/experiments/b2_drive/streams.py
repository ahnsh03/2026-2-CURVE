"""Read only the isolated B2 worker and the Camera-1 pipe. No simulator control."""

import base64
import contextlib
import json
import os
from pathlib import Path
import select
import sys
import subprocess
import time
from quality_estimation.camera_udp import utc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAMERA_HZ = 20
SCORE_HZ = 10
HUD_HZ = 10
INPUT_TTL = 0.150


@contextlib.contextmanager
def pipe(args):
    p = subprocess.Popen(
        args,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    failed = False
    try:
        yield p
    except Exception:
        failed = True
        raise
    finally:
        # Closing stdin requests unsubscribe. Drain the last JPEG even when
        # the reader exits mid-frame. A second timeout must not mask the
        # original inference or camera error during shutdown.
        try:
            p.communicate(timeout=15)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, args)
        except (OSError, subprocess.SubprocessError) as error:
            if not failed:
                raise
            print(f"B2 pipe cleanup failed: {error}", file=sys.stderr, flush=True)


class Worker:
    def __init__(self, process):
        self.process = process
        self.context = self.read(100)
        identity = self.context["perception_identity"]
        if (
            identity["name"] != "B2-5C"
            or identity["marking_classes"] != 5
            or identity["range_m"] != 30
            or self.context["quality_columns"] != 22
            or self.context["uses_ground_truth"]
            or self.context["emits_vehicle_commands"]
            or self.context["automatic_training_admission"]
        ):
            raise ValueError("expected the B2 research pair")

    def read(self, timeout):
        while True:
            if not select.select([self.process.stdout], [], [], timeout)[0]:
                raise TimeoutError("B2 worker stalled")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("B2 worker exited")
            if line.startswith(b"CURVE "):
                return json.loads(line[6:])

    def request(self, key, session, jpeg=None, timeout=20):
        blob = None if jpeg is None else base64.b64encode(jpeg).decode("ascii")
        self.process.stdin.write(
            (json.dumps([key, session, blob]) + "\n").encode("ascii")
        )
        self.process.stdin.flush()
        return self.read(timeout)


def meta(seq, secs, nsecs, transport):
    return dict(
        received_utc=utc(),
        ros_header_seq=seq,
        ros_stamp_seconds=secs,
        ros_stamp_nanoseconds=nsecs,
        ros_frame_id="Camera-1",
        transport=transport,
    )


def replay(folder, stop):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    if not files:
        raise ValueError("no ordered JPEG frames")
    start = time.monotonic()
    for seq, path in enumerate(files):
        data = path.read_bytes()
        if stop.wait(max(0, start + seq / CAMERA_HZ - time.monotonic())):
            break
        yield data, meta(seq, *divmod(time.time_ns(), 10**9), "jpeg_replay"), 0.0


def packets(stream, stop):
    """Read a bounded ROS header and JPEG. A partial write must not block stop."""
    buf = bytearray()
    header = None
    while not stop.is_set():
        if not select.select([stream], [], [], 0.2)[0]:
            continue
        chunk = os.read(stream.fileno(), 65536)
        if not chunk:
            if header is not None or buf:
                raise EOFError("incomplete camera message")
            raise RuntimeError("ROS subscriber exited")
        buf.extend(chunk)
        while buf and not stop.is_set():
            if header is None:
                pos = buf.find(b"\n")
                if pos > 256 or (pos == -1 and len(buf) > 256):
                    raise ValueError("invalid camera header")
                if pos == -1:
                    break
                header = json.loads(buf[:pos])
                del buf[: pos + 1]
                length, seq, s, n, rx = header
                if type(length) is not int or not 0 < length <= 2 * 1024**2:
                    raise ValueError("invalid camera message size")
            if len(buf) < length:
                break
            data = bytes(buf[:length])
            del buf[:length]
            header = None
            yield data, seq, s, n, rx


def camera(container, stop, sync):
    script = (HERE / "ros_camera.py").resolve(strict=True)
    if not script.is_file():
        raise ValueError("expected a ROS camera script")
    args = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--network",
        "container:" + container,
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs",
        "/tmp:rw,size=128m",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "ROS_LOG_DIR=/tmp/curve_logs",
        "-e",
        "ROS_MASTER_URI=http://127.0.0.1:11311",
        "-e",
        "ROS_IP=127.0.0.1",
        "--mount",
        f"type=bind,src={script},dst=/camera.py,readonly",
        os.getenv("ML_QUALITY_ROS_IMAGE", "ml-quality-ros:noetic"),
        "python3",
        "-B",
        "/camera.py",
    ]
    with pipe(args) as p:
        for data, seq, s, n, rx in packets(p.stdout, stop):
            delay = time.time() - (s + n / 1e9 if sync else rx)
            if sync and (s <= 0 or not -0.05 <= delay <= 86400):
                raise ValueError("synchronized header required")
            yield data, meta(seq, s, n, "ros1_compressed_image"), max(0, delay)
