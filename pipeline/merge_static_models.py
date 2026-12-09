"""Merge COLMAP fragments of a static-camera object take (StaticCamSplat §7.6).

Why not `colmap model_merger`: it failed on every pair here, even with 20 shared
frames. In an object-centred capture the virtual cameras of two overlapping
fragments sit in a tight cluster, so a similarity fitted to shared camera centres
is ill-conditioned, and fragments share few triangulated points because LK tracks
are cut at the seams.

What this uses instead, all of it physical:

  * rotation    -- each shared frame gives R_b^T R_a; these agree to a few degrees,
                   so their chordal mean is the fragment-to-fragment rotation.
  * scale       -- the real camera never moves, so in every fragment the virtual
                   camera is ~the same distance from the object. Each fragment is
                   first normalised to median camera-to-object distance 1.
  * translation -- mean residual of the shared camera centres once rotation and
                   scale are fixed (a small correction).

Fragments are added greedily, the one with most frames shared with the merged set
first. Output is a poses-only text model; then COLMAP re-triangulates every track
with the merged poses and runs a global bundle adjustment with intrinsics fixed:

    <out>/poses/    cameras.txt, images.txt (no 2D points), points3D.txt (empty)
    <out>/tri/      colmap point_triangulator
    <out>/ba/       colmap bundle_adjuster (focal, principal point, distortion fixed)
"""
import argparse
import os
import subprocess
import sys

import numpy as np


def qvec_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_qvec(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def project_to_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def run(cmd, log):
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    with open(log, "w") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(cmd[:2])} (see {log})")


def load_model(sparse_dir, tmp):
    """{name: (image_id, camera_id, R_w2c, C)}, points (N,3), cameras.txt text."""
    os.makedirs(tmp, exist_ok=True)
    run(["colmap", "model_converter", "--input_path", sparse_dir,
         "--output_path", tmp, "--output_type", "TXT"], os.path.join(tmp, "convert.log"))
    with open(os.path.join(tmp, "images.txt")) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    images = {}
    for head in lines[::2]:
        p = head.split()
        R = qvec_to_rot(np.array(p[1:5], float))
        t = np.array(p[5:8], float)
        images[p[9]] = (int(p[0]), int(p[8]), R, -R.T @ t)
    with open(os.path.join(tmp, "points3D.txt")) as f:
        pts = np.array([[float(v) for v in ln.split()[1:4]] for ln in f if not ln.startswith("#")])
    with open(os.path.join(tmp, "cameras.txt")) as f:
        cams = f.read()
    return images, pts, cams


def normalise(images, pts):
    """Object centre to the origin, median camera distance to 1."""
    c = np.median(pts, axis=0)
    d = np.median([np.linalg.norm(C - c) for (_i, _c, _R, C) in images.values()])
    return {n: (i, cam, R, (C - c) / d) for n, (i, cam, R, C) in images.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="sparse/N dirs to merge")
    ap.add_argument("--database", required=True, help="the COLMAP db the models came from")
    ap.add_argument("--images", required=True, help="image dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-shared", type=int, default=3,
                    help="frames a fragment must share with the merged set")
    ap.add_argument("--max-rot-dev", type=float, default=10.0,
                    help="reject a link whose median per-frame rotation deviation "
                         "exceeds this, in degrees")
    args = ap.parse_args()

    tmp = os.path.join(args.out, "_txt")
    frags = []
    for k, m in enumerate(args.models):
        imgs, pts, cams = load_model(m, os.path.join(tmp, str(k)))
        frags.append({"path": m, "images": normalise(imgs, pts), "cams": cams})
        print(f"  fragment {k}: {m}  {len(imgs)} images")

    order = sorted(range(len(frags)), key=lambda k: -len(frags[k]["images"]))
    merged = dict(frags[order[0]]["images"])
    todo = order[1:]
    print(f"\n  reference: fragment {order[0]} ({len(merged)} images)")

    while todo:
        shared = {k: set(frags[k]["images"]) & set(merged) for k in todo}
        k = max(todo, key=lambda j: len(shared[j]))
        if len(shared[k]) < args.min_shared:
            print(f"  stop: no fragment shares >= {args.min_shared} frames with the merged set "
                  f"(left: {todo})")
            break
        todo.remove(k)
        frag = frags[k]["images"]
        names = sorted(shared[k])
        # world_merged <- world_frag rotation, one estimate per shared frame
        Ms = [merged[n][2].T @ frag[n][2] for n in names]
        M = project_to_so3(sum(Ms))
        dev = [rot_angle_deg(Mi @ M.T) for Mi in Ms]
        if np.median(dev) > args.max_rot_dev:
            print(f"  skip fragment {k}: rotation deviation median {np.median(dev):.1f} deg")
            continue
        T = np.mean([merged[n][3] - M @ frag[n][3] for n in names], axis=0)
        res = [np.linalg.norm(merged[n][3] - (M @ frag[n][3] + T)) for n in names]
        added = 0
        for n, (i, cam, R, C) in frag.items():
            if n not in merged:
                merged[n] = (i, cam, R @ M.T, M @ C + T)
                added += 1
        print(f"  + fragment {k}: {len(names)} shared, rot dev median {np.median(dev):.1f} "
              f"max {max(dev):.1f} deg, centre residual median {np.median(res):.3f} "
              f"(units of camera distance), +{added} images -> {len(merged)}")

    poses = os.path.join(args.out, "poses")
    os.makedirs(poses, exist_ok=True)
    with open(os.path.join(poses, "cameras.txt"), "w") as f:
        f.write(frags[order[0]]["cams"])
    with open(os.path.join(poses, "points3D.txt"), "w") as f:
        f.write("")
    with open(os.path.join(poses, "images.txt"), "w") as f:
        for n, (i, cam, R, C) in sorted(merged.items(), key=lambda kv: kv[1][0]):
            q = rot_to_qvec(R)
            t = -R @ C
            f.write(f"{i} {' '.join(f'{v:.12g}' for v in q)} "
                    f"{' '.join(f'{v:.12g}' for v in t)} {cam} {n}\n\n")

    tri = os.path.join(args.out, "tri")
    ba = os.path.join(args.out, "ba")
    os.makedirs(tri, exist_ok=True)
    os.makedirs(ba, exist_ok=True)
    print("\n  point_triangulator ...")
    run(["colmap", "point_triangulator", "--database_path", args.database,
         "--image_path", args.images, "--input_path", poses, "--output_path", tri,
         "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
         "--Mapper.ba_refine_extra_params", "0", "--Mapper.filter_min_tri_angle", "0.5"],
        os.path.join(args.out, "point_triangulator.log"))
    print("  bundle_adjuster ...")
    run(["colmap", "bundle_adjuster", "--input_path", tri, "--output_path", ba,
         "--BundleAdjustment.refine_focal_length", "0",
         "--BundleAdjustment.refine_principal_point", "0",
         "--BundleAdjustment.refine_extra_params", "0"],
        os.path.join(args.out, "bundle_adjuster.log"))
    for name, path in (("triangulated", tri), ("bundle-adjusted", ba)):
        r = subprocess.run(["colmap", "model_analyzer", "--path", path],
                           check=False, capture_output=True, text=True)
        keep = [ln.split("] ")[-1] for ln in (r.stdout + r.stderr).splitlines()
                if any(k in ln for k in ("Registered images", "Points:", "Mean track length",
                                         "Mean reprojection error"))]
        print(f"  {name}: " + " | ".join(keep))


if __name__ == "__main__":
    main()
