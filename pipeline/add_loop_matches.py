"""Merge LoFTR loop-closure matches into an LK track set for COLMAP (StaticCamSplat §7.11).

Input:  <lk>/features/<frame>.png.txt + <lk>/matches.txt   (pipeline/track_frames.py)
        <loops>/pairs.json + <loops>/matches/*.npz            (pipeline/loop_candidates.py)
Output: <out>/features/, <out>/matches.txt, <out>/images -> the LK scene's images

Loop keypoints are appended to each frame's LK keypoint list (deduplicated on a 0.5 px
grid, so several loop pairs touching one frame share keypoints and can form tracks),
and every loop pair with >= --min-inliers becomes an extra raw match block. COLMAP's
matches_importer then verifies them geometrically like any other pair, so a bad loop
pair is rejected there rather than trusted.
"""
import argparse
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lk", required=True)
    ap.add_argument("--loops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-inliers", type=int, default=60)
    args = ap.parse_args()

    with open(os.path.join(args.loops, "pairs.json")) as f:
        pairs = [p for p in json.load(f) if p["inliers"] >= args.min_inliers]
    print(f"  {len(pairs)} loop pairs with >= {args.min_inliers} inliers")

    feat_in = os.path.join(args.lk, "features")
    feat_out = os.path.join(args.out, "features")
    os.makedirs(feat_out, exist_ok=True)

    extra = {}   # frame -> {(qx, qy): index in that frame's extended keypoint list}
    base_n = {}  # frame -> number of LK keypoints

    def kp_index(frame, x, y):
        if frame not in extra:
            with open(os.path.join(feat_in, frame + ".txt")) as f:
                base_n[frame] = int(f.readline().split()[0])
            extra[frame] = {}
        key = (round(x * 2) / 2, round(y * 2) / 2)
        d = extra[frame]
        if key not in d:
            d[key] = base_n[frame] + len(d)
        return d[key]

    blocks = []
    for p in pairs:
        z = np.load(os.path.join(args.loops, "matches", f"{p['a'][:-4]}__{p['b'][:-4]}.npz"))
        ij = []
        seen_a, seen_b = set(), set()
        for (xa, ya), (xb, yb) in zip(z["k0"], z["k1"]):
            i, j = kp_index(p["a"], xa, ya), kp_index(p["b"], xb, yb)
            if i in seen_a or j in seen_b:  # one-to-one after quantisation
                continue
            seen_a.add(i)
            seen_b.add(j)
            ij.append((i, j))
        blocks.append((p["a"], p["b"], ij))

    zeros = " ".join(["0"] * 128)
    for name in os.listdir(feat_in):
        frame = name[:-4]
        src = os.path.join(feat_in, name)
        dst = os.path.join(feat_out, name)
        if frame not in extra:
            shutil.copyfile(src, dst)
            continue
        with open(src) as f:
            lines = f.read().splitlines()
        n = int(lines[0].split()[0])
        add = sorted(extra[frame].items(), key=lambda kv: kv[1])
        with open(dst, "w") as f:
            f.write(f"{n + len(add)} 128\n")
            f.writelines(ln + "\n" for ln in lines[1:n + 1])
            f.writelines(f"{x:.4f} {y:.4f} 1.00 0.00 {zeros}\n" for (x, y), _ in add)

    shutil.copyfile(os.path.join(args.lk, "matches.txt"), os.path.join(args.out, "matches.txt"))
    with open(os.path.join(args.out, "matches.txt"), "a") as f:
        for a, b, ij in blocks:
            f.write(f"{a} {b}\n")
            f.writelines(f"{i} {j}\n" for i, j in ij)
            f.write("\n")
    img = os.path.join(args.out, "images")
    if os.path.lexists(img):
        os.remove(img)
    os.symlink(os.path.realpath(os.path.join(args.lk, "images")), img)
    n_kp = sum(len(d) for d in extra.values())
    print(f"  +{n_kp} keypoints on {len(extra)} frames, +{len(blocks)} match blocks "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
