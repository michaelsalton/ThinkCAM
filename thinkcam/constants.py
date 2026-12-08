import os

import cv2

CAMERA_IP = "169.254.80.199"
# Stream buffers queued on the host. In RawFrameEncoded mode the camera sends
# ~12,500 small buffers/s (~0.5-4 KB each; 1000 buffers cost ~60 MB), so 1000 is
# ~80 ms of headroom for the acquisition loop to absorb a hiccup.
NUM_BUFFERS = 1000
IMAGE_TIMEOUT_MS = 2000
# Rate at which preview frames are rendered and pushed to the GUI.
DISPLAY_FPS = 30.0
# The preview and live probe decode only the newest PREVIEW_WINDOW_MS of the
# raw stream per display frame (~10/33 of it at 30 fps). Decoding all of it
# live costs most of a core and would compete with acquisition for the GIL.
# So the preview shows a 10 ms slice, and the dashboard's live ev/lit-px and
# rate readings are computed on that sample -- they read low (~0.3x) and are
# only good for relative comparison. The full stream is always recorded.
PREVIEW_WINDOW_MS = 10.0
ERC_RATE_LIMIT_MEV = 10.0

BIAS_THRESHOLD_POS = 10
BIAS_THRESHOLD_NEG = 10
BIAS_REFRACTORY = 10
BURST_FILTER_ENABLE = True

DENOISE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

# EVS stream output format. "RawFrameEncoded" passes the camera's native EVT 3.0
# byte stream through untouched (~0.065 ms per buffer); it is recorded as-is and
# decoded afterwards (thinkcam/evt3.py, pipeline/evt3_to_h5.py).
# "XYTPFrame" -- decoded by the SDK -- was used until 2026-12-08: at ~0.42 ms per
# buffer it managed ~2,100 of the camera's ~12,500 buffers/s and silently passed
# on ~1 in 7, so every take recorded with it holds ~15-20% of the events.
EVS_OUTPUT_FORMAT = "RawFrameEncoded"
# GigE stream settings that RawFrameEncoded needs to stay lossless (measured
# headless on 2026-12-08: all 12,500 buffers/s, frame_id steps of exactly 1):
#   - packet resend, so a packet the host misses is re-requested, not lost;
#   - a larger SDK event pool (500 + resend stalled the stream);
#   - packet size auto-negotiated at stream start (9000 with the host MTU at
#     9000; it falls back on its own if the MTU is ever lower).
STREAM_PACKET_RESEND = True
EVS_EVENT_BUFFER_POOL = 2000
STREAM_AUTO_PACKET_SIZE = True

# Raw event recorder
RAW_RECORD_DIR = "recordings"
# Bounded handoff queue between the acquisition QThread and the writer thread,
# measured in camera buffers. If it ever saturates the dropped-buffers counter
# rises (it must stay 0). The writer coalesces everything queued into one file
# write; at ~12,500 buffers/s, 65536 is ~5 s of headroom (~100 MB at most).
RAW_QUEUE_MAXSIZE = 65536
# HDF5 chunk length along the event axis (events.h5 written by evt3_to_h5).
RAW_HDF5_CHUNK = 1_000_000

# --------------------------------------------------------------------------
# Capture probe (plans/01_CaptureDashboard.md)
# --------------------------------------------------------------------------
# The pipeline window is PINNED to the best configuration on record --
# work/phase1b/tracked_mc25k, 25 k events per frame with motion compensation on,
# which produced 12 fragments at mean track length 3.07-4.37. This is a
# correction to Phase1b-Results.md, which used 200 k and judged compensation not
# worth 1.7x the cost: that held for the SIFT path, not the LK one. Changing
# these numbers makes a probe incomparable with every earlier probe, so change
# them only together with a new reference run.
PROBE_EVENTS_PER_FRAME = 25_000
PROBE_STRIDE = 25_000            # no overlap, as that run used
PROBE_MOTION_COMP = True
# track_frames' own default is 10. tracked_mc25k was run at 12, and the
# difference is not cosmetic: with bit-identical LK tracks (81,823 keypoints
# either way), 10 gives 7 fragments with the largest covering 24 frames / 0.63 s,
# and 12 gives 12 fragments with the largest covering 37 frames / 1.04 s -- union
# coverage 55% vs 84%. So it is pinned here too, or a probe is not comparable
# with the one result on record. It is also the first hard evidence for
# plans/01_CaptureDashboard.md §9's suspicion that --max-gap tuning moves
# fragmentation before the sensor is the limit.
PROBE_MAX_GAP = 12

# Events per lit pixel needs TWO windows. Measured on the take every wiki number
# came from: 1.07 ev/lit-px at the 25 k pipeline window, 1.21 at 200 k, 2.27 at
# 2.0 s. A 76x longer window buys 2x the density, because a moving camera paints
# a wider swath rather than building up the same pixels. A >= 5 gate at the
# pipeline window is therefore unreachable by construction; it hangs on the
# reference window instead.
PROBE_REFERENCE_S = 2.0
PROBE_EV_PER_LIT_TARGET = 5.0    # Phase1b-Results.md §9.1, vs the REFERENCE window

PROBE_UPDATE_HZ = 2.0
PROBE_MOTION_SEARCH_EVENTS = 30_000
PROBE_WORK_DIR = "work/probe"

# The GUI venv carries arena_api + PySide6; the analysis tools need numpy/h5py/
# cv2 and the `colmap` binary, which live in a separate environment. The GUI
# shells the full probe out to this interpreter rather than importing it.
PROBE_PYTHON = os.environ.get(
    "THINKCAM_PROBE_PYTHON", os.path.expanduser("~/envs/phase1/bin/python")
)
