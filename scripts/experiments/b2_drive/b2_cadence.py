"""Bounded wait for a second Camera-1 arrival in the B2 research observer."""

from collections import deque


class CameraRate:
    """Track recent valid arrivals independently of the lifetime camera average."""

    stall = 0.30

    def __init__(self):
        self.samples = deque(maxlen=11)
        self.rate = None
        self.slow = False
        self.transitions = 0
        self.resumes = 0

    def observe(self, elapsed):
        if self.samples and elapsed - self.samples[-1] > self.stall:
            self.samples.clear()
            self.slow = False
            self.rate = None
            self.resumes += 1
        self.samples.append(elapsed)
        # A 20 -> 10 Hz step otherwise spends several samples waiting for a
        # second image. Require two extended intervals to ignore a single gap.
        if (
            not self.slow
            and len(self.samples) >= 3
            and elapsed - self.samples[-2] >= 0.085
            and self.samples[-2] - self.samples[-3] >= 0.085
        ):
            self.slow = True
            self.transitions += 1
            self.rate = 2 / (elapsed - self.samples[-3])
        elif len(self.samples) == self.samples.maxlen:
            span = self.samples[-1] - self.samples[0]
            if span <= 0:
                return
            self.rate = (len(self.samples) - 1) / span
            # Use separate thresholds so jitter near the threshold can't toggle every frame.
            slow = self.rate < (18 if self.slow else 15)
            if slow != self.slow:
                self.transitions += 1
                self.slow = slow

    def status(self, elapsed):
        lag = elapsed - self.samples[-1] if self.samples else None
        stalled = lag is not None and lag > self.stall
        return dict(
            input_warning="camera_paused"
            if stalled
            else "low_camera_rate"
            if self.slow
            else None,
            recent_camera_hz=0.0 if stalled else self.rate,
            latest_input_age_seconds=lag,
            rate_transitions=self.transitions,
            camera_resumes=self.resumes,
        )


class Cadence:
    """Use the local receive count, independent of ROS sequence resets.

    The 10 Hz clock limits cumulative submissions. Jitter can move a submission
    up to 80 ms past its slot, retaining the timer's 90 ms spacing floor.
    A missed period resets the clock. Never enqueue work for earlier slots.
    """

    def __init__(self, hz):
        self.period = 1.0 / hz
        self.due = None
        self.previous = None
        self.count = 0
        self.previous_arrival = None

    def next_time(self, received_at, received, *, slow=False):
        """Return a fixed deadline from the latest arrival, even on repeated wakes."""
        if self.previous is None:
            return received_at
        earliest = max(self.due, self.previous + 0.90 * self.period)
        if slow or received - self.count >= 2:
            return earliest

        # Wait up to 90 ms after receipt to leave room before the next
        # 10 Hz frame. Allow 130 ms from the last selected arrival for
        # closely spaced 20 Hz bursts. Using its submission time instead
        # would add any previous wait again when the camera slows down.
        fallback = max(
            received_at + 0.90 * self.period,
            self.previous_arrival + 1.30 * self.period,
        )
        deadline = min(
            fallback, self.due + 0.80 * self.period, self.previous + 1.50 * self.period
        )
        return max(earliest, deadline)

    def submitted(self, now, received, *, received_at):
        """Only a fresh, previously unscored frame consumes a slot."""
        if self.due is None or now >= self.due + self.period:
            self.due = now
        self.due = max(self.due + self.period, now + 0.20 * self.period)
        self.previous_arrival = received_at
        self.previous = now
        self.count = received
