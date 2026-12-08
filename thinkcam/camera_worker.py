import ctypes
import sys
import threading
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QThread, Signal

from arena_api.system import system

from thinkcam.constants import (
    BIAS_REFRACTORY,
    BIAS_THRESHOLD_NEG,
    BIAS_THRESHOLD_POS,
    BURST_FILTER_ENABLE,
    CAMERA_IP,
    DISPLAY_FPS,
    ERC_RATE_LIMIT_MEV,
    EVS_EVENT_BUFFER_POOL,
    EVS_OUTPUT_FORMAT,
    IMAGE_TIMEOUT_MS,
    NUM_BUFFERS,
    PREVIEW_WINDOW_MS,
    STREAM_AUTO_PACKET_SIZE,
    STREAM_PACKET_RESEND,
)
from thinkcam.evt3 import Evt3Decoder, to_xytp
from thinkcam.visualizer import render_events

# ~12.5 camera buffers per millisecond of stream in RawFrameEncoded mode.
_BUFFERS_PER_MS = 12.5

# The four nodes the Biases group in controls.py drives. Names are the ArenaSDK
# nodemap's, and the order is the order they are written in.
BIAS_NODES = ("BiasEventThresholdPositive", "BiasEventThresholdNegative",
              "BiasRefractoryPeriod", "EventBurstFilterEnable")


class CameraWorker(QThread):
    frame_ready = Signal(np.ndarray, dict)
    status_message = Signal(str)
    error = Signal(str)
    connected = Signal(int, int)
    # (settings, ranges, writable_while_streaming) once the stream is up, so the
    # UI can seed its spinboxes from the hardware rather than from constants.py.
    bias_state = Signal(dict, dict, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = QMutex()
        self._running = False
        # Set by MainWindow. The recorder is thread-safe (its own queue/lock),
        # so the acquisition loop can submit batches directly without going
        # through Qt signals — keeps high-rate event data off the GUI thread.
        self.raw_recorder = None
        # Same contract for the live probe: it owns its own mutex and never
        # blocks, so the acquisition loop hands it batches directly.
        self.probe_worker = None
        # Pending bias writes, drained at the top of the acquisition loop.
        # Nodemap writes must happen on the thread that owns the device, so the
        # GUI thread can only leave them here.
        self._pending_biases = None
        self._biases = {
            "BiasEventThresholdPositive": BIAS_THRESHOLD_POS,
            "BiasEventThresholdNegative": BIAS_THRESHOLD_NEG,
            "BiasRefractoryPeriod": BIAS_REFRACTORY,
            "EventBurstFilterEnable": BURST_FILTER_ENABLE,
        }
        # Handoff from the acquisition loop to the display thread: the newest
        # raw buffers, capped to the preview window. The loop only appends
        # under this lock; decoding and rendering happen on the other side.
        self._display_lock = threading.Lock()
        self._display_chunks: deque[bytes] = deque(
            maxlen=max(1, int(PREVIEW_WINDOW_MS * _BUFFERS_PER_MS)))
        self._last_frame_id = 0
        self._display_stop = threading.Event()

    def set_biases(self, settings: dict):
        """Queue a bias change from the GUI thread. Applied on the next loop."""
        with QMutexLocker(self._lock):
            self._pending_biases = dict(settings)

    def biases(self) -> dict:
        """The values currently in effect, for the recording's metadata."""
        with QMutexLocker(self._lock):
            return dict(self._biases)

    def stop(self):
        with QMutexLocker(self._lock):
            self._running = False

    def _connect_device(self, max_tries=6, wait_secs=10):
        system.DEVICE_INFOS_TIMEOUT_MILLISEC = 1000
        system.add_unicast_discovery_device(CAMERA_IP)
        for attempt in range(1, max_tries + 1):
            self.status_message.emit(
                f"Searching for camera… (attempt {attempt}/{max_tries})"
            )
            devices = system.create_device()
            if devices:
                return devices
            time.sleep(wait_secs)
        return None

    def _configure_evs(self, device) -> dict:
        nm = device.nodemap
        tl = device.tl_stream_nodemap

        saved = {
            "AcquisitionMode": nm["AcquisitionMode"].value,
            "EventFormat": nm["EventFormat"].value,
            "ErcEnable": nm["ErcEnable"].value,
            "ErcRateLimit": nm["ErcRateLimit"].value,
        }

        nm["AcquisitionMode"].value = "Continuous"
        # OldestFirst = FIFO: nothing is discarded while free buffers remain.
        tl["StreamBufferHandlingMode"].value = "OldestFirst"
        nm["EventFormat"].value = "EVT3_0"
        nm["ErcEnable"].value = True
        nm["ErcRateLimit"].value = ERC_RATE_LIMIT_MEV
        tl["StreamEvsOutputFormat"].value = EVS_OUTPUT_FORMAT
        # See constants.py: without these the raw stream is not lossless.
        tl["StreamPacketResendEnable"].value = STREAM_PACKET_RESEND
        tl["StreamEvsEventBufferPoolSize"].value = EVS_EVENT_BUFFER_POOL
        tl["StreamAutoNegotiatePacketSize"].value = STREAM_AUTO_PACKET_SIZE

        return saved

    def _apply_biases(self, nm, settings: dict) -> dict:
        """Write the bias nodes; return whatever each one held beforehand.

        Shared by the pre-stream configuration and the live mailbox drain, so a
        bias set the same way in both places cannot drift between them. Every
        access stays inside try/except, matching the rest of this file: a node
        the firmware does not expose must not take the stream down.
        """
        saved = {}
        applied = {}
        for node_name, new_val in settings.items():
            try:
                node = nm[node_name]
                saved[node_name] = node.value
                node.value = new_val
                applied[node_name] = node.value
            except Exception:
                pass
        if applied:
            with QMutexLocker(self._lock):
                self._biases.update(applied)
        return saved

    def _configure_noise_filters(self, device) -> dict:
        return self._apply_biases(device.nodemap, self.biases())

    def _probe_bias_nodes(self, nm) -> tuple[dict, dict, bool]:
        """VERIFY-FIRST (plan §5): are these nodes writable WHILE streaming?

        Every write in this file before this change happened before
        start_stream(), so the answer was never established. IMX636 biases are
        generally live-writable, but ArenaSDK may mark the nodes read-only while
        acquiring. This asks the nodemap directly, after the stream is up, and
        the UI is built around the answer rather than around an assumption.

        Also reads each node's legal range, which is the second unknown -- the
        spinboxes are seeded from node.min/node.max where they exist and fall
        back to the constants where they do not.
        """
        settings, ranges = {}, {}
        writable = True
        for name in BIAS_NODES:
            try:
                node = nm[name]
                settings[name] = node.value
                if not bool(getattr(node, "is_writable", True)):
                    writable = False
                lo, hi = getattr(node, "min", None), getattr(node, "max", None)
                if lo is not None and hi is not None:
                    ranges[name] = (lo, hi)
            except Exception:
                continue
        return settings, ranges, writable

    @staticmethod
    def _copy_raw(buffer) -> bytes:
        """Copy a RawFrameEncoded buffer's EVT3 bytes.

        The copy is required because the buffer is requeued to the camera
        immediately after. This is the only per-buffer work besides
        get/requeue: at ~12,500 buffers/s there is no budget for decoding here.
        """
        return ctypes.string_at(buffer.pdata, buffer.size_filled)

    def _restore_settings(self, device, *saved_dicts):
        nm = device.nodemap
        for saved in saved_dicts:
            for key, val in saved.items():
                try:
                    nm[key].value = val
                except Exception:
                    pass

    def _display_loop(self, tl, width: int, height: int):
        """Decode a sample, render the preview, feed the probe, read stats.

        Runs off the acquisition thread, which only copies bytes. Each display
        interval it decodes the newest PREVIEW_WINDOW_MS of raw buffers (see
        constants.py for why only a sample). The decoder keeps time state
        across samples but forgets row/vector base, since the buffers between
        samples were never shown to it.
        """
        display_interval = 1.0 / DISPLAY_FPS
        decoder = Evt3Decoder()
        while not self._display_stop.wait(display_interval):
            with self._display_lock:
                chunks = list(self._display_chunks)
                self._display_chunks.clear()
                frame_id = self._last_frame_id

            t0 = time.perf_counter()
            decoder.reset_spatial()
            x, y, t, p = decoder.decode(b"".join(chunks))
            batch = to_xytp(x, y, t, p)
            if self.probe_worker is not None:
                self.probe_worker.submit(batch)
            bgr, pos_count, neg_count = render_events(batch, width, height)
            render_ms = (time.perf_counter() - t0) * 1000.0

            stats = {
                "frame_id": frame_id,
                "render_ms": render_ms,
                "pos_count": pos_count,
                "neg_count": neg_count,
                "biases": self.biases(),
            }
            for key, node in (("gvsp_fps", "StreamEvsGvspFrameRate"),
                              ("throughput", "StreamEvsLinkThroughput")):
                try:
                    stats[key] = tl[node].value
                except Exception:
                    stats[key] = 0
            # The SDK's StreamEvsEventRate reads 0 in RawFrameEncoded mode; the
            # decoded sample gives the instantaneous rate directly.
            span_s = (t[-1] - t[0]) / 1e6 if len(t) > 1 else 0.0
            stats["event_rate"] = len(t) / span_s if span_s > 0 else 0.0

            self.frame_ready.emit(bgr, stats)

    def run(self):
        # The display thread (decode + render) and the GUI thread hold the GIL
        # while they work; with the default 5 ms switch interval either could
        # keep this loop waiting for ~60 camera buffers' worth of time.
        sys.setswitchinterval(0.0005)

        self._running = True
        devices = self._connect_device()
        if not devices:
            self.error.emit("No camera found. Check connection and retry.")
            return

        # Camera enumerates once per transport (GVCP + TCP); pick the first
        # and don't fall through to system.select_device(), which prompts on stdin.
        device = devices[0]
        nm = device.nodemap
        tl = device.tl_stream_nodemap
        width = nm["Width"].value
        height = nm["Height"].value

        self.connected.emit(width, height)
        self.status_message.emit(f"Connected: {width}x{height}")

        saved_evs = self._configure_evs(device)
        saved_noise = self._configure_noise_filters(device)
        device.start_stream(NUM_BUFFERS)

        # Answered on hardware, after start_stream, and reported to the UI --
        # see _probe_bias_nodes.
        bias_now, bias_ranges, bias_writable = self._probe_bias_nodes(nm)
        self.bias_state.emit(bias_now, bias_ranges, bias_writable)
        self.status_message.emit(
            "Biases writable while streaming" if bias_writable else
            "Biases are READ-ONLY while streaming — stop the stream to change them")

        # The camera delivers buffers far faster than the GUI can paint, so we
        # consume every buffer here and a separate thread renders one
        # accumulated frame per display interval (see _display_loop).
        self._display_stop.clear()
        display = threading.Thread(
            target=self._display_loop, args=(tl, width, height), daemon=True)
        display.start()
        last_frame_id = 0
        recorder = self.raw_recorder

        try:
            while True:
                with QMutexLocker(self._lock):
                    if not self._running:
                        break

                with QMutexLocker(self._lock):
                    pending, self._pending_biases = self._pending_biases, None
                if pending:
                    self._apply_biases(nm, pending)

                try:
                    buffer = device.get_buffer(timeout=IMAGE_TIMEOUT_MS)
                except Exception:
                    if recorder is not None:
                        recorder.note_stream_loss(timeouts=1)
                    continue

                if buffer.is_incomplete:
                    device.requeue_buffer(buffer)
                    if recorder is not None:
                        recorder.note_stream_loss(incomplete=1)
                    continue

                # In RawFrameEncoded mode frame_id counts up by exactly one per
                # buffer (verified on hardware), so a skip means buffers never
                # reached us. Only forward jumps are counted: a backward step is
                # the id wrapping, and would undercount by at most one.
                frame_id = buffer.frame_id
                if last_frame_id and frame_id > last_frame_id + 1 and recorder is not None:
                    recorder.note_stream_loss(lost=frame_id - last_frame_id - 1)
                last_frame_id = frame_id

                data = self._copy_raw(buffer)
                device.requeue_buffer(buffer)

                # Lossless: every buffer is recorded, regardless of display rate.
                if recorder is not None and recorder.is_recording:
                    recorder.submit(data)

                # The deque keeps only the newest PREVIEW_WINDOW_MS of buffers;
                # the display thread decodes them for the preview and probe.
                with self._display_lock:
                    self._display_chunks.append(data)
                    self._last_frame_id = frame_id

        finally:
            self._display_stop.set()
            display.join(timeout=2.0)
            try:
                device.stop_stream()
            except Exception:
                pass
            self._restore_settings(device, saved_evs, saved_noise)
            system.destroy_device()
