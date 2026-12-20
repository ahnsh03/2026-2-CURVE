"""Bounded FIFO for the B2 recorder. Only the monitor mutates clip membership."""

import hashlib
import math
import queue
import shutil
import threading
from functools import partial

from .scored_recording import ScoredRecorder


class QueuedScoredRecorder(ScoredRecorder):
    """One writer owns JPEG, selection journal and clip finalization, in that order.

    A row enqueued by the monitor can still acquire a score during the grace
    period. The disk thread adds only the hash until the monitor hands the
    completed clip to _seal. The writer never takes the monitor lock.
    """

    max_jobs = 512
    control_slots = 8

    def __init__(self, *args, queue_bytes, **kwargs):
        if queue_bytes <= 0:
            raise ValueError("positive writer byte limit required")
        super().__init__(*args, **kwargs)
        self.queue_bytes = queue_bytes
        self.pending_bytes = self.peak_bytes = self.reserved = 0
        self.pending_jobs = self.peak_jobs = 0
        self.failed = None
        self._lock = threading.Lock()
        # Reserve control slots for the current trigger journal and final seals.
        self._jobs = queue.Queue(maxsize=self.max_jobs)
        self._thread = None

    def metrics(self):
        with self._lock:
            return dict(
                writer_queue_bytes=self.queue_bytes,
                writer_max_jobs=self.max_jobs,
                writer_pending_bytes=self.pending_bytes,
                writer_peak_bytes=self.peak_bytes,
                writer_pending_jobs=self.pending_jobs,
                writer_peak_jobs=self.peak_jobs,
                writer_error=self.failed,
            )

    def _submit(self, fn, *args, size=0, seal=False):
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="b2-writer", daemon=True
            )
            self._thread.start()
        with self._lock:
            if size:
                if self.stopped_reason:
                    return False
                if self.reserved + size > self.max_bytes:
                    self.stopped_reason = "event_byte_limit"
                    return False
                if (
                    self.pending_jobs >= self.max_jobs - self.control_slots
                    or self.pending_bytes + size > self.queue_bytes
                ):
                    self.stopped_reason = "writer_queue_limit"
                    return False
            if self.pending_jobs >= self.max_jobs:
                self.stopped_reason = self.failed = "writer_control_limit"
                return False
            self.reserved += size
            self.pending_bytes += size
            self.pending_jobs += 1
            self.peak_bytes = max(self.pending_bytes, self.peak_bytes)
            self.peak_jobs = max(self.pending_jobs, self.peak_jobs)
            self._jobs.put_nowait((partial(fn, *args), size, seal))
        return True

    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                self._jobs.task_done()
                return
            callback, size, seal = job
            try:
                if not self.failed or seal:
                    callback()
            except Exception as exc:
                with self._lock:
                    self.failed = self.failed or "writer_" + type(exc).__name__
                    self.stopped_reason = self.failed
            finally:
                with self._lock:
                    self.pending_bytes -= size
                    self.pending_jobs -= 1
                self._jobs.task_done()
                del callback, job

    def trigger(self, event, elapsed):
        # Do not create a continuation if even its first frame cannot fit.
        if self.active is None and not self.stopped_reason:
            with self._lock:
                if self.pending_jobs + 1 >= self.max_jobs - self.control_slots:
                    self.stopped_reason = "writer_queue_limit"
                    return False
        return super().trigger(event, elapsed)

    def _open(self, destination):
        # Include directory creation in the FIFO, before the first JPEG.
        self._submit(destination.mkdir)

    def _store_frame(self, state, frame):
        data = frame["data"]
        name = f"frame_{len(state['rows']):06d}.jpg"
        row = dict(
            frame["metadata"],
            image=name,
            bytes=len(data),
            receiver_elapsed_seconds=frame["elapsed"],
        )
        if not self._submit(
            self._save, state["destination"] / name, data, row, size=len(data)
        ):
            return False
        state["rows"].append(row)
        return True

    def _save(self, path, data, row):
        if shutil.disk_usage(self.root).free < self.min_free + len(data):
            with self._lock:
                self.failed = self.stopped_reason = "low_disk"
            return
        with path.open("xb") as f:
            if f.write(data) != len(data):
                raise OSError("short JPEG write")
        row["sha256"] = hashlib.sha256(data).hexdigest()
        self.total += len(data)

    def journal(self, write, *args):
        # Reaching this job means all earlier writes, including the anchor,
        # succeeded. The callback publishes a commit only after the journal.
        return self._submit(write, *args)

    def _seal(self, state, reason):
        self._submit(self._finish_writes, state, reason, seal=True)

    def _finish_writes(self, state, reason):
        rows = [r for r in state["rows"] if "sha256" in r]
        keys = {r["source_id"] for r in rows}
        state["rows"] = rows
        state["bytes"] = sum(r["bytes"] for r in rows)
        state["triggers"] = [r for r in state["triggers"] if r["sample_id"] in keys]
        super()._seal(state, self.failed or reason)

    def flush(self):
        self._jobs.join()

    def close(self):
        self._finish("receiver_stopped")
        self.advance(math.inf)
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join()
        return super().close()
