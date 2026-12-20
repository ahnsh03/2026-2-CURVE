"""Original RGB at prediction times and near high scores, only within event clips."""

from collections import deque
import math

from .event_recording import ClipRecorder


class ScoredRecorder(ClipRecorder):
    """Keep a bounded full-rate ring. The monitor serializes observe, score and tick."""

    radius = 0.250
    max_lag = 2.0  # EventOnlyMonitor rejects older results.

    def __init__(self, root, *, threshold, ring_bytes=64 * 1024**2, **kw):
        super().__init__(root, ring_bytes=ring_bytes, **kw)
        self.threshold = threshold
        self.high_until = -math.inf
        self.last_scored = -math.inf
        self.sealing = deque()
        self.evictions = 0

    def observe(self, data, metadata, elapsed):
        if not math.isfinite(elapsed) or elapsed < self.last_sample:
            raise ValueError("invalid input time")
        self.advance(elapsed)
        if self.active and elapsed > self.active["until"]:
            self._finish("post_window_complete")
        self.last_sample = elapsed
        item = dict(
            data=bytes(data), elapsed=elapsed, metadata=dict(metadata, scored=False)
        )
        self.ring.append(item)
        self.ring_size += len(data)
        while self.ring and (
            elapsed - self.ring[0]["elapsed"] > self.pre
            or self.ring_size > self.ring_limit
        ):
            if elapsed - self.ring[0]["elapsed"] <= self.pre:
                self.evictions += 1
            self.ring_size -= len(self.ring.popleft()["data"])
        if elapsed <= self.high_until:
            item["metadata"]["near_high_score"] = True
            self._include(item)

    def scored(self, source, pred, priority):
        """Always associate predictions by immutable source ID, never by nearest image."""
        t = source["elapsed"]
        if t <= self.last_scored:
            raise ValueError("duplicate or out-of-order prediction")
        self.last_scored = t
        key = source["source_id"]
        item = next(
            (v for v in reversed(self.ring) if v["metadata"]["source_id"] == key), None
        )
        if item is None:
            # Preserve the in-flight image even under RAM pressure.
            item = dict(
                elapsed=t, data=source["data"], metadata=dict(source["metadata"])
            )
            if len(item["data"]) > self.ring_limit:
                raise ValueError("prediction exceeds ring capacity")
            while self.ring and self.ring_size + len(item["data"]) > self.ring_limit:
                self.ring_size -= len(self.ring.popleft()["data"])
                self.evictions += 1
            self.ring.appendleft(item)
            self.ring_size += len(item["data"])
        item["metadata"].update(
            scored=True,
            review_score=priority,
            estimated_iou=float(pred["estimated_iou"]),
        )
        self._include(item)
        if priority >= self.threshold:
            self.high_until = t + self.radius
            for v in reversed(self.ring):
                if v["elapsed"] < t - self.radius:
                    break
                if v["elapsed"] <= self.high_until:
                    v["metadata"]["near_high_score"] = True
                    self._include(v)

    def trigger(self, event, elapsed):
        key = event["sample_id"]
        if self.stopped_reason:
            return False
        if self.active:
            if key not in self.active.get("by_id", {}):
                return False
        elif not any(
            v["metadata"]["source_id"] == key
            and v["metadata"]["scored"]
            and elapsed - v["elapsed"] <= self.pre
            for v in self.ring
        ):
            return False
        accepted = super().trigger(event, elapsed)
        # The quota can stop the initial flush *after* the trigger was saved
        # if the worker returned while more originals were arriving.
        return accepted or bool(
            self.stopped_reason
            and self.sealing
            and event in self.sealing[-1]["triggers"]
        )

    def _include(self, item):
        # A late score can cover the last frames of a just-finished clip.
        for state in self.sealing:
            self._append_selected(state, item)
        if self.active:
            self._write(item)

    def _append_selected(self, state, item):
        if (
            self.stopped_reason
            or not state["start"] - self.pre <= item["elapsed"] <= state["until"]
        ):
            return
        meta = item["metadata"]
        if not (meta["scored"] or meta.get("near_high_score")):
            return
        index = state.setdefault("by_id", {})
        if meta["source_id"] in index:
            # May have been written before inference due to a preceding high score.
            index[meta["source_id"]].update(meta)
            return
        if self._store_frame(state, item):
            index[meta["source_id"]] = state["rows"][-1]

    def _write(self, frame):
        self._append_selected(self.active, frame)
        if self.stopped_reason:
            self._finish(self.stopped_reason)

    def _finish(self, reason):
        state, self.active = self.active, None
        if state is None:
            return
        # A quota can interrupt writing the initial pre-buffer before the
        # triggering frame. A partial clip must never claim that missing anchor.
        ids = state.get("by_id", {})
        state["triggers"] = [t for t in state["triggers"] if t["sample_id"] in ids]
        state["reason"] = reason
        self.sealing.append(state)

    def advance(self, elapsed):
        while (
            self.sealing
            and elapsed > self.sealing[0]["until"] + self.radius + self.max_lag
        ):
            state = self.sealing.popleft()
            state["rows"].sort(key=lambda r: r["receiver_elapsed_seconds"])
            self._seal(state, state["reason"])

    def close(self):
        self._finish("receiver_stopped")
        self.advance(math.inf)
        return super().close()
