"""Find loop-closure candidates by appearance: LoFTR on all far-apart frame pairs.

StaticCamSplat §7.11. LK tracks only link frames ~0.25 s apart, so pose error drifts.
Revisits of an earlier view, far apart in time, are the long-range constraints that
stop it. Poses can't be trusted to find them (they drift), so this matches every pair
of every --step-th frame at least --min-dt seconds apart, by appearance:

    LoFTR (kornia, 'outdoor') on masked, half-size E2VID frames
    -> keep confident matches inside both object masks
    -> undistort, essential-matrix RANSAC with the calibrated K (1.5 px)

Writes <out>/pairs.json: one entry per pair with matches and E-inliers, sorted by
inliers. Matched keypoints of pairs with >= --save-min inliers go to <out>/matches/
as .npz (full-resolution distorted pixel coordinates, inlier-filtered).
"""
import argparse
import itertools
import json
import os
import time

import cv2
import kornia.feature as KF
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--intrinsics", required=True, help="calib intrinsics.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--min-dt", type=float, default=2.0)
    ap.add_argument("--min-mask", type=float, default=0.05, help="skip frames with less object")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--save-min", type=int, default=40)
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.frames) if f.endswith(".png"))
    ts = np.loadtxt(os.path.join(args.frames, "timestamps.txt"))
    with open(args.intrinsics) as f:
        c = json.load(f)
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    D = np.array(c["distortion"][:4])

    dev = "cuda"
    S = args.scale
    sel, imgs, msks = [], {}, {}
    for i in range(0, len(names), args.step):
        n = names[i]
        m = cv2.imread(os.path.join(args.masks, n + ".png"), 0)
        if (m > 0).mean() < args.min_mask:
            continue
        im = cv2.imread(os.path.join(args.frames, n), 0)
        im = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
        im = im[: im.shape[0] // 8 * 8, : im.shape[1] // 8 * 8]
        imgs[n] = torch.from_numpy(im).float()[None, None].to(dev) / 255
        msks[n] = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        sel.append((n, float(ts[i])))
    pairs = [(a, b) for a, b in itertools.combinations(sel, 2) if b[1] - a[1] >= args.min_dt]
    print(f"  {len(sel)} frames, {len(pairs)} pairs (>= {args.min_dt} s apart)")

    matcher = KF.LoFTR(pretrained="outdoor").to(dev).eval()
    os.makedirs(os.path.join(args.out, "matches"), exist_ok=True)
    res = []
    t0 = time.time()
    for k, ((a, ta), (b, tb)) in enumerate(pairs):
        with torch.no_grad():
            o = matcher({"image0": imgs[a], "image1": imgs[b]})
        k0 = o["keypoints0"].cpu().numpy()
        k1 = o["keypoints1"].cpu().numpy()
        keep = (o["confidence"].cpu().numpy() > args.conf) \
            & msks[a][k0[:, 1].astype(int), k0[:, 0].astype(int)] \
            & msks[b][k1[:, 1].astype(int), k1[:, 0].astype(int)]
        k0, k1 = k0[keep] / S, k1[keep] / S
        inl_n = 0
        if len(k0) >= 8:
            u0 = cv2.undistortPoints(k0.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
            u1 = cv2.undistortPoints(k1.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
            E, inl = cv2.findEssentialMat(u0, u1, K, cv2.RANSAC, 0.999, 1.5)
            if E is not None:
                inl = inl.ravel().astype(bool)
                inl_n = int(inl.sum())
                if inl_n >= args.save_min:
                    np.savez(os.path.join(args.out, "matches", f"{a[:-4]}__{b[:-4]}.npz"),
                             k0=k0[inl], k1=k1[inl])
        res.append({"a": a, "b": b, "ta": ta, "tb": tb, "matches": len(k0),
                    "inliers": inl_n})
        if (k + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"    {k + 1}/{len(pairs)}  {el / 60:.1f} min, eta "
                  f"{el / (k + 1) * (len(pairs) - k - 1) / 60:.1f} min", flush=True)
    res.sort(key=lambda r: -r["inliers"])
    with open(os.path.join(args.out, "pairs.json"), "w") as f:
        json.dump(res, f, indent=0)
    inl = np.array([r["inliers"] for r in res])
    print(f"  done: pairs with >= 40 / 100 / 200 inliers: {(inl >= 40).sum()} / "
          f"{(inl >= 100).sum()} / {(inl >= 200).sum()}")


if __name__ == "__main__":
    main()
