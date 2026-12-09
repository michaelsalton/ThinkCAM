"""Per-frame object masks for static-camera takes (StaticCamSplat §3 step 3).

For each E2VID frame, take the exact events that built it, measure local event
density, and keep the region that is clearly above the sensor's noise floor.
Writes COLMAP-style masks: <out>/<image_name>.png, 255 = use, 0 = ignore.
"""
import argparse
import glob
import json
import os
import re

import cv2
import h5py
import numpy as np


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes. Pad first so the flood seed (0,0) is always background."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood)          # 255 only where the flood couldn't reach
    return (padded | holes)[1:-1, 1:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="recordings/<take> (needs events.h5)")
    ap.add_argument("--frames", required=True, help="E2VID frames dir (frame_<end>.png)")
    ap.add_argument("--out", required=True, help="mask output dir")
    ap.add_argument("--window", type=int, default=322560, help="events per E2VID window")
    ap.add_argument("--noise-rate", type=float, default=0.43,
                    help="noise floor, ev/px/s (from the silence take)")
    ap.add_argument("--sigma", type=float, default=6.0, help="density blur, px")
    ap.add_argument("--k", type=float, default=8.0, help="threshold = k x expected noise")
    ap.add_argument("--dilate", type=int, default=15, help="dilation radius, px")
    args = ap.parse_args()

    ev = h5py.File(os.path.join(args.input, "events.h5"), "r")["events"]
    W, H = int(ev.attrs["width"]), int(ev.attrs["height"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
    os.makedirs(args.out, exist_ok=True)

    stats = []
    for path in sorted(glob.glob(os.path.join(args.frames, "frame_*.png"))):
        name = os.path.basename(path)
        end = int(re.search(r"frame_(\d+)", name).group(1))
        start = max(0, end - args.window)
        x = ev["x"][start:end].astype(np.int64)
        y = ev["y"][start:end].astype(np.int64)
        t = ev["t"][start:end]
        dur_s = (t[-1] - t[0]) / 1e6

        # 1. splat events into a count image, 2. blur -> density
        count = np.bincount(y * W + x, minlength=W * H).reshape(H, W).astype(np.float32)
        density = cv2.GaussianBlur(count, (0, 0), args.sigma)

        # 3. threshold relative to the noise expected in THIS window's duration
        noise = args.noise_rate * dur_s
        mask = (density > args.k * noise).astype(np.uint8)

        # 4. keep the largest blob (the object), drop stray specks
        n, labels, cc, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 1:
            mask = (labels == 1 + np.argmax(cc[1:, cv2.CC_STAT_AREA])).astype(np.uint8)

        # 5. grow a little, then fill the untextured interior
        mask = fill_holes(cv2.dilate(mask, kernel) * 255)

        # COLMAP looks up the mask for image "a.png" as "a.png.png"
        cv2.imwrite(os.path.join(args.out, name + ".png"), mask)

        on = mask > 0
        border = bool(on[0].any() or on[-1].any() or on[:, 0].any() or on[:, -1].any())
        stats.append({"frame": name, "dur_ms": round(dur_s * 1e3, 1),
                      "area": round(float(on.mean()), 4), "touches_border": border})

    with open(os.path.join(args.out, "mask_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    empty = sum(s["area"] == 0 for s in stats)
    edge = sum(s["touches_border"] for s in stats)
    print(f"{len(stats)} masks -> {args.out}   empty: {empty}   touching border: {edge}")


if __name__ == "__main__":
    main()
