"""Calibrate the event camera's intrinsics from a blinking-checkerboard take.

The calibration page (scripts/calib_blink.html) inverts a checkerboard at a fixed
rate. Every inversion makes every square fire, so a short window of events after
each flip, painted by polarity, looks like an ordinary checkerboard photo. We
find the flips, build one such image per flip, detect the inner corners, and
hand all the views to OpenCV's standard calibration.

Writes intrinsics.json into the calib take, fills the take's metadata.json
"intrinsics" block, and optionally copies the result into object takes:

    python -m pipeline.calibrate_checkerboard recordings/<calib_take> \
        --square-mm 21.0 --apply-to recordings/<object_take>
"""

import argparse
import json
import os

import cv2
import h5py
import numpy as np

PIXEL_PITCH_MM = 0.00486  # IMX636 pixel size, for reporting focal length in mm


def load_times_ms(e) -> np.ndarray:
    t = e["t"][:]  # float64 us; ~3.8 GB for a 60 s take, so work in place
    t -= t[0]
    t /= 1e3
    return t


def find_flips(tm: np.ndarray, period_ms: float) -> np.ndarray:
    """Return the start time (ms) of every flip in the take.

    A flip shows up as a sudden jump in the event rate. Hand motion also makes
    events, so the plain detector misses many flips -- but the flips come from
    the laptop's clock at an exact period, so we fit a regular grid through the
    ones we do catch and then use every slot of that grid.
    """
    h, _ = np.histogram(tm, bins=np.arange(0, tm[-1], 1.0))  # 1 ms bins
    sm = np.convolve(h, np.ones(5) / 5, "same")
    onsets, last = [], -1e9
    for i in range(60, len(sm)):
        base = sm[i - 60:i - 10].mean()
        if sm[i] > 2.5 * base + 2000 and i - last > 0.6 * period_ms:
            onsets.append(i)
            last = i
    onsets = np.asarray(onsets, float)
    if len(onsets) < 5:
        raise RuntimeError(f"only {len(onsets)} flips detected -- is this a calib take?")

    # Least-squares fit onset = offset + k * period, dropping outliers.
    k = np.round((onsets - onsets[0]) / period_ms)
    for _ in range(3):
        A = np.vstack([k, np.ones_like(k)]).T
        (period, offset), *_ = np.linalg.lstsq(A, onsets, rcond=None)
        keep = np.abs(onsets - A @ [period, offset]) < 15
        onsets, k = onsets[keep], k[keep]
    first = offset - np.floor(offset / period) * period
    grid = np.arange(first, tm[-1] - 50, period) - 3  # start a bit before the jump
    print(f"flip grid: period {period:.3f} ms, {len(grid)} flips "
          f"({len(onsets)} seen directly)")
    return grid[grid > 0]


def flip_image(e, tm, start_ms, window_ms, width, height) -> np.ndarray:
    """Polarity image of the events in [start, start + window): ON -> white, OFF -> black."""
    a, b = np.searchsorted(tm, [start_ms, start_ms + window_ms])
    x = e["x"][a:b].astype(np.intp)
    y = e["y"][a:b].astype(np.intp)
    s = np.where(e["p"][a:b] > 0, 1.0, -1.0).astype(np.float32)
    img = np.zeros((height, width), np.float32)
    np.add.at(img, (y, x), s)
    img = cv2.GaussianBlur(img, (0, 0), 3)  # pixels fire sparsely; blur fills squares in
    scale = np.percentile(np.abs(img), 99) + 1e-6
    return np.clip(128 + 127 * img / scale, 0, 255).astype(np.uint8)


def detect_corners(e, tm, flips, pattern, window_ms, width, height):
    times, corners = [], []
    for f in flips:
        img = flip_image(e, tm, f, window_ms, width, height)
        ok, c = cv2.findChessboardCornersSB(img, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            times.append(f)
            corners.append(c.reshape(-1, 2).astype(np.float32))
    print(f"corners found on {len(corners)}/{len(flips)} flips")
    return np.asarray(times), corners


def motion_px(c1, c2) -> float:
    # Corner order can flip 180 deg between the normal and inverted board, so
    # compare sorted coordinates rather than corner-by-corner.
    return float(np.abs(np.sort(c1, 0) - np.sort(c2, 0)).max())


def drop_moving(times, corners, period_ms, max_motion_px):
    """Keep views where the board barely moved relative to a neighbouring flip.

    The image integrates ~45 ms of events, so a moving board is smeared like a
    long exposure, which biases the corner positions.
    """
    keep = []
    for i in range(len(corners)):
        best = np.inf
        for j in (i - 1, i + 1):
            if 0 <= j < len(corners) and abs(times[j] - times[i]) < 1.1 * period_ms:
                best = min(best, motion_px(corners[i], corners[j]))
        if best <= max_motion_px:
            keep.append(i)
    print(f"{len(keep)}/{len(corners)} views steady (<= {max_motion_px} px between flips)")
    return [corners[i] for i in keep]


def calibrate(corners, pattern, square_mm, width, height, max_view_err_px):
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm

    # k3 (the r^6 distortion term) is fixed at 0: with a 16 mm lens there isn't
    # enough distortion to pin it down, and leaving it free lets it overfit.
    flags = cv2.CALIB_FIX_K3
    views = list(corners)
    while True:
        rms, K, D, rvecs, tvecs, std_in, _, per_view = cv2.calibrateCameraExtended(
            [obj] * len(views), views, (width, height), None, None, flags=flags)
        per_view = per_view.ravel()
        worst = int(np.argmax(per_view))
        if per_view[worst] <= max_view_err_px or len(views) <= 10:
            break
        views.pop(worst)  # throw out the single worst view and refit
    return rms, K, D, std_in.ravel(), len(views)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", help="calib take directory (contains events.h5)")
    ap.add_argument("--square-mm", type=float, required=True, help="checkerboard square size")
    ap.add_argument("--cols", type=int, default=10, help="squares across (page default 10)")
    ap.add_argument("--rows", type=int, default=7, help="squares down (page default 7)")
    ap.add_argument("--flips-per-s", type=float, default=4.0, help="page flip rate")
    ap.add_argument("--window-ms", type=float, default=45.0,
                    help="events per flip image; must cover the monitor's ~30 ms top-to-bottom redraw")
    ap.add_argument("--max-motion-px", type=float, default=8.0)
    ap.add_argument("--max-view-err-px", type=float, default=1.5)
    ap.add_argument("--apply-to", nargs="*", default=[], help="object takes to copy intrinsics into")
    ap.add_argument("--dry-run", action="store_true", help="print results, write nothing")
    args = ap.parse_args()

    meta_path = os.path.join(args.take, "metadata.json")
    meta = json.load(open(meta_path))
    width, height = meta.get("resolution", [1280, 720])
    pattern = (args.cols - 1, args.rows - 1)  # OpenCV wants INNER corners
    period_ms = 1000.0 / args.flips_per_s

    e = h5py.File(os.path.join(args.take, "events.h5"), "r")["events"]
    tm = load_times_ms(e)
    flips = find_flips(tm, period_ms)
    times, corners = detect_corners(e, tm, flips, pattern, args.window_ms, width, height)
    corners = drop_moving(times, corners, period_ms, args.max_motion_px)
    rms, K, D, std, n = calibrate(corners, pattern, args.square_mm, width, height,
                                  args.max_view_err_px)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print(f"\nviews used {n}, RMS reprojection error {rms:.3f} px")
    print(f"fx {fx:.1f} +/- {std[0]:.1f}   fy {fy:.1f} +/- {std[1]:.1f}   "
          f"(f = {fx * PIXEL_PITCH_MM:.2f} mm)")
    print(f"cx {cx:.1f} +/- {std[2]:.1f}   cy {cy:.1f} +/- {std[3]:.1f}")
    print(f"distortion k1 k2 p1 p2 k3 = {np.round(D.ravel(), 4).tolist()}")

    intr = {
        "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        "distortion": [float(v) for v in D.ravel()],  # OpenCV order k1 k2 p1 p2 k3
        "calibrated": True,
        "source_take": os.path.basename(os.path.normpath(args.take)),
        "rms_px": float(rms),
        "views": n,
        "square_mm": args.square_mm,
    }
    if args.dry_run:
        return
    with open(os.path.join(args.take, "intrinsics.json"), "w") as f:
        json.dump(intr, f, indent=2)
    for d in [args.take] + args.apply_to:
        p = os.path.join(d, "metadata.json")
        m = json.load(open(p))
        m["intrinsics"] = intr
        with open(p, "w") as f:
            json.dump(m, f, indent=2)
        print(f"wrote intrinsics -> {p}")


if __name__ == "__main__":
    main()
