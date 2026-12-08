"""Streaming decoder for Prophesee EVT 3.0, the camera's native event encoding.

The recorder stores the camera's RawFrameEncoded stream byte for byte
(events.evt3). Decoding happens afterwards (pipeline/evt3_to_h5.py) and, on a
small sample, for the live preview. Doing it in the SDK instead (XYTPFrame)
costs ~0.42 ms per buffer against the camera's ~12,500 buffers/s, and the SDK
silently passed on only ~1 buffer in 7 -- every take before 2026-12-08 holds
~15-20% of the sensor's events.

EVT3 is a stream of 16-bit little-endian words; the top 4 bits are the type:

  0x0 ADDR_Y      y = w & 0x7FF                    (sets the current row)
  0x2 ADDR_X      one event: x = w & 0x7FF, p = bit 11
  0x3 VECT_BASE_X x = w & 0x7FF, p = bit 11        (base for the vectors below)
  0x4 VECT_12     12-bit mask: pixels base..base+11 fired; then base += 12
  0x5 VECT_8       8-bit mask: pixels base..base+7  fired; then base += 8
  0x6 TIME_LOW    t[11:0]
  0x8 TIME_HIGH   t[23:12]  (24-bit microsecond counter, wraps every 16.78 s)

Other types (triggers, ERC/monitoring, continuations) are skipped. The stream
also contains 0x7 and 0x9 words, which the EVT3 spec does not define; they are
skipped too, and the decoded output checks out (sensor-range coordinates,
monotonic 1 us timestamps, every blink-page flip present), but they are
unexplained.

The decoder is stateful: row, time and vector base carry from one chunk to the
next, so a take can be decoded in pieces with bounded memory. Each step is a
forward-fill over the word array -- the vectorised form of "remember the last
ADDR_Y / TIME_HIGH / ... seen".
"""

import numpy as np

_ADDR_Y, _ADDR_X, _VECT_BASE_X, _VECT_12, _VECT_8 = 0x0, 0x2, 0x3, 0x4, 0x5
_TIME_LOW, _TIME_HIGH = 0x6, 0x8


def _ffill(mask: np.ndarray, values: np.ndarray, initial: int):
    """Value of the last position where `mask` held, or `initial` before any.

    Also returns the index of that position (-1 where it falls back to initial).
    """
    idx = np.where(mask, np.arange(len(mask)), -1)
    np.maximum.accumulate(idx, out=idx)
    return np.where(idx >= 0, values[np.maximum(idx, 0)], initial), idx


class Evt3Decoder:
    """Decode an EVT3 byte stream chunk by chunk.

    decode(chunk) returns (x, y, t, p) int64 arrays in stream order, with t in
    microseconds, unwrapped across the 24-bit counter wrap. Events whose row,
    time or vector base is not yet known (the start of a stream joined
    mid-way, as the preview does) are dropped.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._pending = b""   # odd trailing byte
        self._y = -1
        self._hi = -1
        self._lo = 0
        self._wraps = 0
        self._base = -1
        self._pol = 0
        self._vec_off = 0     # vector increments since the last VECT_BASE_X

    def reset_spatial(self):
        """Forget row and vector base but keep time (for sampled decoding)."""
        self._pending = b""
        self._y = -1
        self._base = -1
        self._vec_off = 0

    def decode(self, chunk: bytes):
        data = self._pending + chunk
        n = len(data) // 2
        self._pending = data[2 * n:]
        empty = np.empty(0, np.int64)
        if n == 0:
            return empty, empty, empty, empty
        w = np.frombuffer(data, dtype="<u2", count=n).astype(np.int64)
        typ = w >> 12
        v11 = w & 0x7FF
        v12 = w & 0xFFF
        bit11 = (w >> 11) & 1

        # --- time: TIME_HIGH counts 4096 ms-ish steps and wraps at 24 bits
        is_hi = typ == _TIME_HIGH
        hi, _ = _ffill(is_hi, v12, self._hi)
        lo, _ = _ffill(typ == _TIME_LOW, v12, self._lo)
        hi_pos = np.nonzero(is_hi)[0]
        wrap_mark = np.zeros(n, np.int64)
        if len(hi_pos):
            prev = np.concatenate(([self._hi], v12[hi_pos[:-1]]))
            wrapped = (prev >= 0) & (v12[hi_pos] < prev - 2048)
            wrap_mark[hi_pos[wrapped]] = 1
        wraps = self._wraps + np.cumsum(wrap_mark)
        t = (wraps << 24) | (hi << 12) | lo

        # --- row
        y, _ = _ffill(typ == _ADDR_Y, v11, self._y)

        # --- vector base: last VECT_BASE_X plus the increments since it
        is_base = typ == _VECT_BASE_X
        base, base_idx = _ffill(is_base, v11, self._base)
        pol, _ = _ffill(is_base, bit11, self._pol)
        inc = np.where(typ == _VECT_12, 12, np.where(typ == _VECT_8, 8, 0))
        before = np.cumsum(inc) - inc           # increments strictly before i
        off = np.where(base_idx >= 0,
                       before - before[np.maximum(base_idx, 0)],
                       self._vec_off + before)
        vx = base + off

        # --- events: singles, then every set bit of each vector word
        # (source word index, x, p, x is known)
        parts = []
        s = np.nonzero(typ == _ADDR_X)[0]
        parts.append((s, v11[s], bit11[s], np.ones(len(s), bool)))
        for code, nbits in ((_VECT_12, 12), (_VECT_8, 8)):
            m = np.nonzero(typ == code)[0]
            if len(m):
                r, k = np.nonzero((w[m, None] >> np.arange(nbits)) & 1)
                mi = m[r]
                parts.append((mi, vx[mi] + k, pol[mi], base[mi] >= 0))
        src = np.concatenate([q[0] for q in parts])
        order = np.argsort(src, kind="stable")   # back to stream order
        src = src[order]
        ex = np.concatenate([q[1] for q in parts])[order]
        ep = np.concatenate([q[2] for q in parts])[order]
        x_known = np.concatenate([q[3] for q in parts])[order]
        ey, et = y[src], t[src]
        ok = x_known & (ey >= 0) & (hi[src] >= 0)

        # --- carry state to the next chunk
        self._y = int(y[-1])
        self._hi = int(hi[-1])
        self._lo = int(lo[-1])
        self._wraps = int(wraps[-1])
        self._base = int(base[-1])
        self._pol = int(pol[-1])
        self._vec_off = int(off[-1] + inc[-1])

        return ex[ok], ey[ok], et[ok], ep[ok]


def decode_file(path: str, chunk_bytes: int = 64 << 20):
    """Yield (x, y, t, p) per chunk of an .evt3 file."""
    dec = Evt3Decoder()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            yield dec.decode(chunk)


def to_xytp(x, y, t, p) -> np.ndarray:
    """(N, 4) float32 (x, y, t, p), the layout render_events and the probe take.

    float32 rounds t to ~128 us at typical counter values: fine for the preview
    and live probe, not for recording (the converter writes float64).
    """
    return np.stack([x, y, t, p], axis=1).astype(np.float32)
