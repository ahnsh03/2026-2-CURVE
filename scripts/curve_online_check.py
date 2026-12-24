"""Host checks for scripts/curve_online.sh. No GPU libraries needed."""
import base64
import json
import os
from pathlib import Path
import socket
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.bridge import sha256_file
from quality_estimation.event_runtime import event_runtime


def check_mounts(services, inference, sessions):
    expected = {inference: {"/repo": (str(ROOT), True)},
                "ros": {"/workspace": (str(ROOT), True), "/sessions": (sessions, False)}}
    if set(services) != set(expected):
        raise ValueError("Choose exactly one GPU profile and the ROS bridge")
    for name, mounts in expected.items():
        actual = {}
        for volume in services[name]["volumes"]:
            if volume["type"] != "bind" or volume.get("bind", {}).get("create_host_path") is not False:
                raise ValueError("Unsafe bind mount in " + name)
            actual[volume["target"]] = (volume["source"], volume.get("read_only", False))
        if actual != mounts:
            raise ValueError(f"Unexpected host paths or permissions for {name}: {actual}")
        print(name, services[name]["image"], actual)


def check_health(spec, context):
    for key in ("perception_identity", "bundle_manifest_sha256"):
        if context.get(key) != spec[key]:
            raise ValueError("Running model differs from current.json: " + key)
    if (context.get("uses_ground_truth") is not False or context.get("emits_vehicle_commands") is not False
            or context.get("scene_monitor_sha256") != spec["bundle_manifest_sha256"]
            or not context.get("implementation_sha256")):
        raise ValueError("Unexpected inference service configuration")
    for relative, digest in context["implementation_sha256"].items():
        path = (ROOT / relative).resolve()
        path.relative_to(ROOT)
        if sha256_file(path) != digest:
            raise ValueError(f"Stale inference process ({relative}). Stop and restart the stack.")
    print(context["gpu"], context["bundle_name"], context["quality_columns"], context["review_columns"])


def http_json(port, path):
    with urlopen(f"http://127.0.0.1:{port}/{path}", timeout=3) as response:
        return json.load(response)


def bridge_ready():
    # Docker can accept TCP before rosbridge has started.
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = ("GET / HTTP/1.1\r\nHost: 127.0.0.1:9090\r\nUpgrade: websocket\r\n"
               "Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
               f"Sec-WebSocket-Key: {key}\r\n\r\n")
    try:
        with socket.create_connection(("127.0.0.1", 9090), timeout=2) as sock:
            sock.sendall(request.encode("ascii"))
            with sock.makefile("rb") as stream:
                return stream.readline(128).startswith(b"HTTP/1.1 101 ")
    except OSError:
        return False


def wait_ready(spec):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            data = http_json(8081, "health")
            if data.get("ready") and bridge_ready():
                check_health(spec, data["context"])
                return
        except OSError:
            pass  # Container is still booting.
        time.sleep(1)
    raise SystemExit("CURVE did not become ready. Check docker logs for both services.")


def main(action):
    if action == "status":
        print("ROS bridge 9090:", "ready" if bridge_ready() else "offline")
        for name, port, path in [("inference", 8081, "health"), ("monitor UI", 8765, "state")]:
            try:
                data = http_json(port, path)
                state = "ready" if data.get("ready", True) else "starting"
                if path == "state" and data.get("recording"):
                    state = "recording"
            except (OSError, ValueError):
                state = "offline"
            print(f"{name} {port}:", state)
    elif action == "config":
        check_mounts(json.load(sys.stdin)["services"], sys.argv[2], os.environ["ML_SHADOW_ROOT"])
    else:
        spec, _ = event_runtime(ROOT / "models/online/current.json", ROOT)
        if action == "ready":
            wait_ready(spec)
        else:
            print("CURVE", spec["runtime_version"], spec["perception_release"])


if __name__ == "__main__":
    main(sys.argv[1])
