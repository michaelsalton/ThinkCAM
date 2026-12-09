"""Build a COLMAP scene from E2VID frames + event masks (StaticCamSplat §3 step 4).

Drops frames whose mask is (nearly) empty, subsamples the rest evenly, and copies
frames and masks into:

    <out>/images/<frame>.png
    <out>/masks/<frame>.png.png      (COLMAP's mask naming: image name + ".png")
    <out>/frames.json                selected frames, event index, timestamp, mask area

Run COLMAP on it with scripts/run_colmap_static.sh.
"""
import argparse
import json
import os
import re
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", required=True, help="E2VID frames dir (with timestamps.txt)")
    ap.add_argument("--masks", required=True, help="event_masks output dir")
    ap.add_argument("--out", required=True, help="scene dir to create")
    ap.add_argument("--n", type=int, default=250, help="frames to keep (evenly spaced)")
    ap.add_argument("--min-area", type=float, default=0.02, help="drop masks below this")
    ap.add_argument("--max-area", type=float, default=1.0, help="drop masks above this")
    args = ap.parse_args()

    with open(os.path.join(args.masks, "mask_stats.json")) as f:
        stats = json.load(f)
    stamps = np.loadtxt(os.path.join(args.frames, "timestamps.txt"))
    # E2VID writes one timestamp per frame, in frame order; frame names sort the same way
    assert len(stamps) == len(stats), (len(stamps), len(stats))

    usable = [
        dict(s, index=i, t_s=float(stamps[i]),
             event_end=int(re.search(r"frame_(\d+)", s["frame"]).group(1)))
        for i, s in enumerate(stats)
        if args.min_area <= s["area"] <= args.max_area
    ]
    keep_idx = np.unique(np.linspace(0, len(usable) - 1, min(args.n, len(usable))).round().astype(int))
    keep = [usable[i] for i in keep_idx]

    img_dir = os.path.join(args.out, "images")
    msk_dir = os.path.join(args.out, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)
    for s in keep:
        shutil.copy2(os.path.join(args.frames, s["frame"]), os.path.join(img_dir, s["frame"]))
        mask = s["frame"] + ".png"
        shutil.copy2(os.path.join(args.masks, mask), os.path.join(msk_dir, mask))

    with open(os.path.join(args.out, "frames.json"), "w") as f:
        json.dump(keep, f, indent=1)
    span = keep[-1]["t_s"] - keep[0]["t_s"]
    print(f"{len(stats)} frames, {len(usable)} usable "
          f"(area {args.min_area}-{args.max_area}), kept {len(keep)} over {span:.1f} s "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
