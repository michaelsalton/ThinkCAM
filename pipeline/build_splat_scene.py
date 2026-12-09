"""Event-3DGS scene from a COLMAP model of a static-camera object take (StaticCamSplat §3 step 7).

    <out>/_masked/<frame>.png   E2VID frame with the background set to black (object mask)
    <out>/undist/               colmap image_undistorter output (PINHOLE cameras)
    <out>/images      -> undist/images
    <out>/sparse/0    -> undist/sparse
    <out>/images_event, <out>/renders -> images

Event-3DGS's loader always reads images_event/ and renders/; for an intensity-only
(--gray, no --event) run both just point at images/. For an --event run, replace
images_event with integrated-event frames undistorted the same way.

Masking: the static background never fires, so E2VID fills it with a hallucinated
grey haze that drifts over time. Blacking it out gives 3DGS a consistent void that
matches a black background colour (Event-3DGS's default), instead of asking it to
explain the haze with floaters.

--normalize: see the comment at its use; StaticCamSplat §7.8.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np


def run(cmd, log):
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    with open(log, "w") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(cmd[:2])} (see {log})")


def link(target, name):
    if os.path.lexists(name):
        os.remove(name)
    os.symlink(target, name)


def subset_model(txt, start, count, dst):
    """Keep `count` consecutive images (sorted by name) from `start`; write a TXT model.

    Points keep only observations from kept images and are dropped below 2 of them;
    2D points that lose their 3D point are reset to -1, and frames.txt is filtered to
    the kept image ids, so COLMAP loads the result as a consistent model.
    """
    def data(path):
        with open(path) as f:
            return [ln.rstrip("\n") for ln in f if not ln.startswith("#")]

    img_lines = data(os.path.join(txt, "images.txt"))
    images = sorted(zip(img_lines[::2], img_lines[1::2]), key=lambda hp: hp[0].split()[9])
    keep = images[start:start + count]
    if not keep:
        sys.exit(f"--start {start} is past the model's {len(images)} images")
    keep_ids = {int(h.split()[0]) for h, _ in keep}

    pts = {}
    for ln in data(os.path.join(txt, "points3D.txt")):
        v = ln.split()
        track = [(int(v[i]), int(v[i + 1])) for i in range(8, len(v), 2)]
        track = [(i, j) for i, j in track if i in keep_ids]
        if len(track) >= 2:
            pts[int(v[0])] = " ".join(v[:8] + [f"{i} {j}" for i, j in track])

    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "images.txt"), "w") as f:
        for head, p2d in keep:
            v = p2d.split()
            for k in range(2, len(v), 3):
                if int(v[k]) != -1 and int(v[k]) not in pts:
                    v[k] = "-1"
            f.write(head + "\n" + " ".join(v) + "\n")
    with open(os.path.join(dst, "points3D.txt"), "w") as f:
        f.writelines(line + "\n" for line in pts.values())
    with open(os.path.join(dst, "frames.txt"), "w") as f:
        f.writelines(ln + "\n" for ln in data(os.path.join(txt, "frames.txt"))
                     if int(ln.split()[-1]) in keep_ids)
    for name in ("cameras.txt", "rigs.txt"):
        with open(os.path.join(txt, name)) as src, open(os.path.join(dst, name), "w") as out:
            out.write(src.read())
    names = [h.split()[9] for h, _ in keep]
    print(f"  subset: images {start}..{start + len(keep) - 1} of {len(images)} "
          f"({names[0]} .. {names[-1]}), {len(pts)} points with >= 2 views")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP sparse model dir")
    ap.add_argument("--frames", required=True, help="E2VID frames dir")
    ap.add_argument("--masks", required=True, help="event_masks dir (<frame>.png.png)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-mask", action="store_true", help="keep E2VID's background")
    ap.add_argument("--normalize", action="store_true",
                    help="per-frame gain+bias so the object region has the same mean/std "
                         "in every frame (undoes E2VID's per-frame tone mapping)")
    ap.add_argument("--start", type=int, default=None,
                    help="with --count: keep only images start..start+count-1 (sorted by name)")
    ap.add_argument("--count", type=int, default=None)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    txt = os.path.join(out, "_txt")
    os.makedirs(txt, exist_ok=True)
    run(["colmap", "model_converter", "--input_path", args.model, "--output_path", txt,
         "--output_type", "TXT"], os.path.join(out, "model_converter.log"))
    model = args.model
    if args.count is not None:
        model = os.path.join(out, "_subset")
        names = subset_model(txt, args.start or 0, args.count, model)
    else:
        with open(os.path.join(txt, "images.txt")) as f:
            names = [ln.split()[9] for ln in [ln for ln in f if not ln.startswith("#")][::2]]

    frames, masks = {}, {}
    for n in names:
        img = cv2.imread(os.path.join(args.frames, n), cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"Missing frame {n} in {args.frames}")
        m = cv2.imread(os.path.join(args.masks, n + ".png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            sys.exit(f"Missing mask for {n} in {args.masks}")
        frames[n], masks[n] = img, m > 0

    if args.normalize:
        # E2VID --auto_hdr tone-maps every frame on its own, so one surface gets a
        # different brightness in every view. Give the object region of every frame
        # the median mean and median std over all frames (a per-frame gain + bias).
        stats = {n: (frames[n][masks[n]].mean(), frames[n][masks[n]].std() + 1e-6)
                 for n in names if masks[n].any()}
        mu_t = float(np.median([s[0] for s in stats.values()]))
        sd_t = float(np.median([s[1] for s in stats.values()]))
        for n, (mu, sd) in stats.items():
            f = (frames[n].astype(np.float32) - mu) / sd * sd_t + mu_t
            frames[n] = np.clip(f, 1, 255).round().astype(np.uint8)  # 1: keep object off pure black
        gains = [sd_t / s[1] for s in stats.values()]
        print(f"  normalised object region to mean {mu_t:.1f}, std {sd_t:.1f} "
              f"(per-frame gain p5 {np.percentile(gains, 5):.2f} .. p95 {np.percentile(gains, 95):.2f})")

    masked = os.path.join(out, "_masked")
    os.makedirs(masked, exist_ok=True)
    for n in names:
        img = frames[n]
        if not args.no_mask:
            img[~masks[n]] = 0
        cv2.imwrite(os.path.join(masked, n), img)
    print(f"  {len(names)} frames {'(background kept)' if args.no_mask else 'masked'} -> {masked}")

    undist = os.path.join(out, "undist")
    run(["colmap", "image_undistorter", "--image_path", masked, "--input_path", model,
         "--output_path", undist, "--output_type", "COLMAP"],
        os.path.join(out, "image_undistorter.log"))
    os.makedirs(os.path.join(out, "sparse"), exist_ok=True)
    link(os.path.join(undist, "sparse"), os.path.join(out, "sparse", "0"))
    link(os.path.join(undist, "images"), os.path.join(out, "images"))
    link(os.path.join(out, "images"), os.path.join(out, "images_event"))
    link(os.path.join(out, "images"), os.path.join(out, "renders"))
    print(f"  undistorted -> {undist}\n  scene ready: {out}")


if __name__ == "__main__":
    main()
