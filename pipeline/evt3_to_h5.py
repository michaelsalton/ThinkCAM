"""Decode a take's raw EVT3 stream (events.evt3) into events.h5.

The recorder stores the camera's native byte stream and this script produces
the same events.h5 layout as before -- group "events" with x/y uint16,
t float64 (microseconds, now integer-exact: EVT3 carries 1 us timestamps, where
the old XYTP path rounded them through float32 to ~128 us), p int8 {0,1} -- so
nothing downstream changes. metadata.json gains the decoded event count.

The recorder launches this automatically when a take stops (in its own process,
so decoding never competes with acquisition). Run it by hand to redo one:

    python -m pipeline.evt3_to_h5 recordings/<take>
"""

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thinkcam.constants import RAW_HDF5_CHUNK as CHUNK_EVENTS  # noqa: E402
from thinkcam.evt3 import decode_file  # noqa: E402


def convert(take_dir: str) -> dict:
    src = os.path.join(take_dir, "events.evt3")
    dst = os.path.join(take_dir, "events.h5")
    meta_path = os.path.join(take_dir, "metadata.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    width, height = meta.get("resolution", [1280, 720])

    t0 = time.monotonic()
    tmp = dst + ".partial"
    n = 0
    out_of_range = 0
    t_first = t_last = None
    backsteps = 0
    with h5py.File(tmp, "w") as h5:
        grp = h5.create_group("events")
        common = dict(shape=(0,), maxshape=(None,), chunks=(CHUNK_EVENTS,))
        dsets = {
            "x": grp.create_dataset("x", dtype=np.uint16, **common),
            "y": grp.create_dataset("y", dtype=np.uint16, **common),
            "t": grp.create_dataset("t", dtype=np.float64, **common),
            "p": grp.create_dataset("p", dtype=np.int8, **common),
        }
        grp.attrs["width"] = width
        grp.attrs["height"] = height
        grp.attrs["polarity_encoding"] = "0_neg_1_pos"
        grp.attrs["t_unit"] = "microseconds"
        grp.attrs["sensor"] = "IMX636"
        grp.attrs["source"] = "events.evt3 (EVT 3.0)"

        for x, y, t, p in decode_file(src):
            keep = (x < width) & (y < height)
            out_of_range += int((~keep).sum())
            x, y, t, p = x[keep], y[keep], t[keep], p[keep]
            if len(t) == 0:
                continue
            if t_last is not None and t[0] < t_last:
                backsteps += 1
            backsteps += int((np.diff(t) < 0).sum())
            t_first = t[0] if t_first is None else t_first
            t_last = t[-1]
            m = len(t)
            for name, data in (("x", x), ("y", y), ("t", t), ("p", p)):
                d = dsets[name]
                d.resize((n + m,))
                d[n:] = data.astype(d.dtype)
            n += m
    os.replace(tmp, dst)

    span = (t_last - t_first) / 1e6 if n else 0.0
    report = {
        "event_count": n,
        "event_span_s": round(span, 3),
        "events_out_of_range": out_of_range,
        "timestamp_backsteps": backsteps,
        "decode_s": round(time.monotonic() - t0, 1),
    }
    if meta:
        meta["event_count"] = n
        meta["decoded"] = report
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take_dir", help="recordings/<take> containing events.evt3")
    args = ap.parse_args()
    report = convert(args.take_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
