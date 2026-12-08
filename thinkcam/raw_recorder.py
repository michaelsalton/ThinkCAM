import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from thinkcam.constants import (
    BIAS_REFRACTORY,
    BIAS_THRESHOLD_NEG,
    BIAS_THRESHOLD_POS,
    BURST_FILTER_ENABLE,
    RAW_QUEUE_MAXSIZE,
    RAW_RECORD_DIR,
)

# Sentinel pushed onto the queue to tell the writer thread to drain and exit.
_STOP = object()

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# What a take holds: events.evt3 is the camera's RawFrameEncoded stream, byte
# for byte (Prophesee EVT 3.0). Nothing is decoded while recording -- decoding
# in the SDK (the old XYTPFrame path) could not keep up and silently kept ~1
# buffer in 7. When a take stops, pipeline/evt3_to_h5.py runs in its own
# process and writes events.h5 in the layout the pipeline has always read:
# x/y uint16, t float64 microseconds (now integer-exact), p int8 {0,1}.


class RawEventRecorder:
    """Lossless raw-event recorder.

    Acquisition runs in a QThread; this recorder owns a bounded queue and a
    dedicated writer thread so file I/O never stalls the camera loop. The
    camera worker calls submit() with each buffer's bytes; the writer thread
    appends them to events.evt3. If the queue ever saturates, buffers are
    dropped and counted (the counter must stay 0).
    """

    def __init__(self, output_root: str = RAW_RECORD_DIR):
        self._output_root = output_root

        self._queue: queue.Queue = queue.Queue(maxsize=RAW_QUEUE_MAXSIZE)
        self._thread: threading.Thread | None = None
        self._file = None
        self._raw_path: str | None = None
        self._session_dir: str | None = None

        self._is_recording = False
        self._width = 0
        self._height = 0
        self._label = ""
        self._biases: dict = {}
        self._start_monotonic = 0.0
        self._start_utc = ""

        # Updated by the writer/acquisition threads, read by the GUI -> guard.
        self._stats_lock = threading.Lock()
        self._bytes_written = 0
        self._buffers_written = 0
        self._dropped_buffers = 0
        # Losses upstream of submit(), reported by the camera worker: frame_id
        # skips (one id per buffer in RawFrameEncoded mode), incomplete buffers,
        # get_buffer timeouts.
        self._lost_buffers = 0
        self._incomplete_buffers = 0
        self._buffer_timeouts = 0

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, width: int, height: int, label: str = "",
              biases: dict | None = None) -> str:
        """`biases` is the set actually in effect, read back from the camera.

        Before biases were adjustable, _write_metadata hardcoded the four
        constants — which is why all nine existing takes record 10/10/10/true:
        that is all the code could say, not necessarily what the sensor was
        doing. Passing them in makes the sidecar a record instead of an echo.
        Falls back to the constants when the caller has nothing better.
        """
        if self._is_recording:
            return self._session_dir or ""

        self._width = width
        self._height = height
        self._label = label.strip()
        self._biases = dict(biases) if biases else {
            "BiasEventThresholdPositive": BIAS_THRESHOLD_POS,
            "BiasEventThresholdNegative": BIAS_THRESHOLD_NEG,
            "BiasRefractoryPeriod": BIAS_REFRACTORY,
            "EventBurstFilterEnable": BURST_FILTER_ENABLE,
        }

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{ts}_{self._label}" if self._label else ts
        self._session_dir = os.path.join(self._output_root, name)
        os.makedirs(self._session_dir, exist_ok=True)
        self._raw_path = os.path.join(self._session_dir, "events.evt3")
        self._file = open(self._raw_path, "wb", buffering=4 << 20)

        with self._stats_lock:
            self._bytes_written = 0
            self._buffers_written = 0
            self._dropped_buffers = 0
            self._lost_buffers = 0
            self._incomplete_buffers = 0
            self._buffer_timeouts = 0

        self._start_monotonic = time.monotonic()
        self._start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        self._is_recording = True
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()
        return self._session_dir

    def submit(self, data: bytes) -> None:
        """Hand one buffer's raw bytes to the writer thread (non-blocking)."""
        if not self._is_recording or not data:
            return
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            with self._stats_lock:
                self._dropped_buffers += 1

    def note_stream_loss(self, lost: int = 0, incomplete: int = 0,
                         timeouts: int = 0) -> None:
        """Count buffers the camera worker never got to submit."""
        if not self._is_recording:
            return
        with self._stats_lock:
            self._lost_buffers += lost
            self._incomplete_buffers += incomplete
            self._buffer_timeouts += timeouts

    def stop(self) -> str | None:
        if not self._is_recording:
            return None

        # Stop accepting new buffers, then flush whatever is queued.
        self._is_recording = False
        self._queue.put(_STOP)
        if self._thread is not None:
            self._thread.join()
            self._thread = None

        if self._file is not None:
            self._file.close()
            self._file = None

        self._write_metadata()
        session_dir = self._session_dir
        self._start_decode(session_dir)

        self._session_dir = None
        self._raw_path = None
        return session_dir

    def _start_decode(self, session_dir: str | None):
        """Decode events.evt3 -> events.h5 in a separate, lower-priority process.

        A separate process, not a thread: decoding is numpy-heavy and would
        hold the GIL against the acquisition loop if a new take started
        while it ran. Output goes to decode.log in the take directory.
        """
        if not session_dir:
            return
        try:
            log = open(os.path.join(session_dir, "decode.log"), "w")
            subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "pipeline.evt3_to_h5",
                 os.path.abspath(session_dir)],
                cwd=_REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Writer thread
    # ------------------------------------------------------------------

    def _writer_loop(self):
        stop = False
        while not stop:
            item = self._queue.get()
            if item is _STOP:
                break

            # Coalesce everything already queued into one write: the camera
            # delivers ~12,500 small buffers/s, so per-write overhead, not
            # volume (~11 MB/s), is what would make the writer fall behind.
            batch = [item]
            try:
                while True:
                    nxt = self._queue.get_nowait()
                    if nxt is _STOP:
                        stop = True
                        break
                    batch.append(nxt)
            except queue.Empty:
                pass

            try:
                data = b"".join(batch)
                self._file.write(data)
                with self._stats_lock:
                    self._bytes_written += len(data)
                    self._buffers_written += len(batch)
            except Exception:
                # Never let a write error kill the thread mid-take; keep draining
                # so stop() can still close a valid (if truncated) file.
                pass

    # ------------------------------------------------------------------
    # Stats + metadata
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        with self._stats_lock:
            written = self._bytes_written
            dropped = self._dropped_buffers
            lost = self._lost_buffers + self._incomplete_buffers
        elapsed = time.monotonic() - self._start_monotonic if self._is_recording else 0.0
        return {
            "raw_elapsed_s": elapsed,
            "raw_bytes_written": written,
            "raw_byte_rate": written / elapsed if elapsed > 0 else 0.0,
            "raw_dropped_buffers": dropped,
            "raw_lost_buffers": lost,
        }

    def _write_metadata(self):
        if self._session_dir is None:
            return
        with self._stats_lock:
            written = self._bytes_written
            buffers = self._buffers_written
            dropped = self._dropped_buffers
            lost = self._lost_buffers
            incomplete = self._incomplete_buffers
            timeouts = self._buffer_timeouts
        duration = time.monotonic() - self._start_monotonic
        metadata = {
            "sensor": "Sony IMX636 (LUCID TRT009S-E)",
            "resolution": [self._width, self._height],
            "format": "evt3",
            "raw_file": "events.evt3",
            "raw_bytes": written,
            "timestamp_unit": "microseconds",
            "polarity_encoding": "0_neg_1_pos",
            "recording_start_utc": self._start_utc,
            "duration_s": round(duration, 3),
            # Filled in by pipeline/evt3_to_h5.py once events.h5 is written.
            "event_count": None,
            "stream": {
                "buffers_written": buffers,
                "dropped_buffers": dropped,
                "lost_buffers": lost,
                "incomplete_buffers": incomplete,
                "get_buffer_timeouts": timeouts,
            },
            "lossless": dropped == 0 and lost == 0 and incomplete == 0,
            "biases": {
                "threshold_positive":
                    self._biases.get("BiasEventThresholdPositive"),
                "threshold_negative":
                    self._biases.get("BiasEventThresholdNegative"),
                "refractory_period":
                    self._biases.get("BiasRefractoryPeriod"),
                "burst_filter":
                    self._biases.get("EventBurstFilterEnable"),
            },
            "noise_filter": {
                "background_activity_filter": None,
                "duration_us": None,
            },
            "intrinsics": {
                "fx": None, "fy": None, "cx": None, "cy": None,
                "distortion": None,
                "calibrated": False,
            },
            "operator_notes": "",
            "take_label": self._label,
        }
        path = os.path.join(self._session_dir, "metadata.json")
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)
