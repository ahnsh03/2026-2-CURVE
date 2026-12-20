"""Read Camera-1 JPEGs in a dedicated ROS subscriber container. No control topics."""

import json
import os
import select
import sys
import time
import threading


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

    sub = rospy.Subscriber(
        "/image_jpeg/compressed",
        CompressedImage,
        forward,
        queue_size=8,
        buff_size=4 * 1024**2,
    )
    while not rospy.is_shutdown():
        if select.select([sys.stdin], [], [], 0.2)[0] and not os.read(0, 1):
            break
    closing.set()
    sub.unregister()
    with writing:
        out.flush()


if __name__ == "__main__":
    main()
