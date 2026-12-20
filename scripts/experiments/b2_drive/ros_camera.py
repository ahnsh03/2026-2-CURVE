"""Read Camera-1 JPEGs in a dedicated ROS subscriber container. No control topics."""

import json
import os
import select
import sys
import time
import threading
from xmlrpc.client import Error as RPCError

TOPIC = "/image_jpeg/compressed"


def registration_missing(master, node):
    """An idle publisher and a disconnected master both warrant waiting."""
    try:
        code, _, state = master.getSystemState()
    except (OSError, RPCError):
        return False
    return code == 1 and node not in dict(state[1]).get(TOPIC, ())


def main():
    import rospy
    from sensor_msgs.msg import CompressedImage

    out = sys.stdout.buffer
    # ROS log messages must never be mixed into the binary stream.
    sys.stdout = sys.stderr
    if os.environ.get("ROS_LOG_DIR"):
        os.makedirs(os.environ["ROS_LOG_DIR"], mode=0o700, exist_ok=True)
    rospy.init_node("curve_b2_camera", anonymous=True)

    closing = threading.Event()
    writing = threading.Lock()

    def forward(msg):
        if (
            msg.header.frame_id != "Camera-1"
            or not 0 < len(msg.data) <= 2 * 1024 * 1024
        ):
            return
        t = msg.header.stamp
        fields = [len(msg.data), msg.header.seq, t.secs, t.nsecs, time.time()]
        with writing:
            if closing.is_set():
                return
            out.write(json.dumps(fields).encode("ascii") + b"\n")
            out.write(msg.data)
            out.flush()

    def subscribe():
        return rospy.Subscriber(
            TOPIC, CompressedImage, forward, queue_size=8, buff_size=4 * 1024**2
        )

    sub = subscribe()
    next_check = time.monotonic() + 1
    while not rospy.is_shutdown():
        if select.select([sys.stdin], [], [], 0.2)[0] and not os.read(0, 1):
            break
        if time.monotonic() >= next_check:
            next_check = time.monotonic() + 1
            # Connections may outlive the master. Do not disturb a live stream.
            if not sub.get_num_connections() and registration_missing(
                rospy.get_master(), rospy.get_name()
            ):
                sub.unregister()
                sub = subscribe()
                print("B2 camera subscription restored", file=sys.stderr, flush=True)
    closing.set()
    sub.unregister()
    with writing:
        out.flush()


if __name__ == "__main__":
    main()
