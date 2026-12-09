"""Join separately reconstructed fragments at the splat level (StaticCamSplat §7.14).

COLMAP could not merge the fragments (§7.6, §7.11). Instead:
  1. every LoFTR loop match (pipeline/loop_candidates.py) between a frame of fragment A
     and a frame of fragment B becomes a 3D-3D pair, by reading each fragment's trained
     splat depth at the matched pixels;
  2. RANSAC + Umeyama fits a similarity (scale, rotation, translation) B-world -> A-world;
  3. validation: render A's splat from B's aligned cameras and measure its silhouette
     against B's event masks (IoU), vs the unaligned / chance case;
  4. write one COLMAP TXT model with every fragment's cameras in the reference world,
     which pipeline/splat_posopt.py can train on directly.

  python -m pipeline.align_fragments --runs work/static_flower02/po_f0_posopt \
      work/static_flower02/po_f2_posopt ... --models <colmap model per run> \
      --loops work/static_flower02/loops --masks work/static_flower02/masks_dense \
      --out work/static_flower02/joined
The first run is the reference. Fragments are added greedily, most loop matches first.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pipeline.splat_posopt import (
    DEV,
    Frames,
    axis_angle_quat,
    load_model,
    quat_mul,
    quat_rot,
    qvec2rot,
)


class _Cam(Frames):
    def __init__(self, K):
        self.W, self.H, self.fx, self.fy, self.cx, self.cy = K


class Run:
    """A trained fragment: splat params, per-frame poses (normalised world), camera."""

    def __init__(self, path):
        ck = torch.load(f"{path}/splats.pt", weights_only=False)
        self.path, self.ck = path, ck
        self.idx = {n: i for i, n in enumerate(ck["names"])}
        self.cam = _Cam(ck["K"])
        self.rast = self.cam.raster(torch.zeros(3, device=DEV))

    def pose(self, i):
        """Corrected world->cam (R, t) of frame i, normalised world."""
        ck = self.ck
        Rd = quat_rot(axis_angle_quat(ck["dw"][i]))
        return Rd @ ck["R"][i], Rd @ ck["t"][i] + ck["dt"][i]

    @torch.no_grad()
    def render_depth(self, R, t, quat_cam):
        """Alpha and depth (alpha-normalised z) of this splat seen from (R, t)."""
        p = self.ck["p"]
        xyz = p["xyz"] @ R.T + t
        q = quat_mul(quat_cam.expand(len(xyz), 4), F.normalize(p["quat"], dim=-1))
        z = xyz[:, 2:3]
        colors = torch.cat([z, torch.ones_like(z), torch.zeros_like(z)], 1)
        out, _, _ = self.rast(means3D=xyz, means2D=torch.zeros_like(xyz), shs=None,
                              colors_precomp=colors, opacities=torch.sigmoid(p["opa"]),
                              scales=torch.exp(p["log_s"]), rotations=q, cov3D_precomp=None)
        alpha = out[1]
        return alpha, out[0] / alpha.clamp_min(1e-6)

    def quat_of(self, i):
        ck = self.ck
        return quat_mul(axis_angle_quat(ck["dw"][i]), ck["dq"][i])


def to_half_undist(k, cam_full, scale):
    """Full-res distorted pixel coords -> undistorted coords at the training scale."""
    _, _, p = cam_full
    fx, fy, cx, cy, k1, k2, p1, p2 = p
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    u = cv2.undistortPoints(k.reshape(-1, 1, 2).astype(np.float64), K,
                            np.array([k1, k2, p1, p2]), P=K)[:, 0]
    return (u + 0.5) * scale - 0.5


def backproject(run, i, uv):
    """Pixels of frame i -> points in run's normalised world (NaN where not solid)."""
    R, t = run.pose(i)
    alpha, depth = run.render_depth(R, t, run.quat_of(i))
    H, W = alpha.shape
    ui = np.clip(np.round(uv).astype(int), [0, 0], [W - 1, H - 1])
    a = alpha[ui[:, 1], ui[:, 0]].cpu().numpy()
    z = depth[ui[:, 1], ui[:, 0]].cpu().numpy()
    c = run.cam
    xc = np.stack([(uv[:, 0] - c.cx) / c.fx * z, (uv[:, 1] - c.cy) / c.fy * z, z], 1)
    Rn, tn = R.cpu().numpy(), t.cpu().numpy()
    X = (xc - tn) @ Rn  # R^T (xc - t)
    X[a < 0.9] = np.nan
    return X


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    X, Y = src - ms, dst - md
    U, S, Vt = np.linalg.svd(Y.T @ X / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / X.var(0).sum()
    return s, R, md - s * R @ ms


def ransac_sim3(src, dst, thr, iters=4000, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        k = rng.choice(len(src), 4, replace=False)
        s, R, t = umeyama(src[k], dst[k])
        if not (0.2 < s < 5):
            continue
        inl = np.linalg.norm(src @ R.T * s + t - dst, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    s, R, t = umeyama(src[best], dst[best])
    res = np.linalg.norm(src[best] @ R.T * s + t - dst[best], axis=1)
    return s, R, t, best, res


@torch.no_grad()
def silhouette_iou(ref, run, S, masks_dir, cam_full, scale, step=10):
    """Render ref's splat from run's cameras mapped into ref's world by S (run->ref)."""
    s, Rs, ts = S
    Rs_t = torch.tensor(Rs, dtype=torch.float32, device=DEV)
    ts_t = torch.tensor(ts, dtype=torch.float32, device=DEV)
    w, h, p = cam_full
    fx, fy, cx, cy, k1, k2, p1, p2 = p
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    mx, my = cv2.initUndistortRectifyMap(K, np.array([k1, k2, p1, p2]), None, K, (w, h),
                                         cv2.CV_32FC1)
    ious, areas = [], []
    for i in range(0, len(run.ck["names"]), step):
        R, t = run.pose(i)
        # X_run = Rs^T (X_ref - ts) / s, so cam = R Rs^T (X_ref - ts) / s + t; scaling
        # camera coordinates by s leaves the image unchanged: cam' = Rn X_ref + tn
        Rn = R @ Rs_t.T
        tn = t * s - Rn @ ts_t
        qn = quat_mul(run.quat_of(i), rot_to_quat(Rs_t.T))
        alpha, _ = ref.render_depth(Rn, tn, qn)
        m = cv2.imread(f"{masks_dir}/{run.ck['names'][i]}.png", 0)
        m = cv2.resize(cv2.remap(m, mx, my, cv2.INTER_NEAREST), (run.cam.W, run.cam.H),
                       interpolation=cv2.INTER_NEAREST) > 127
        a = alpha.cpu().numpy() > 0.5
        ious.append((a & m).sum() / max((a | m).sum(), 1))
        areas.append(m.mean())
    return float(np.mean(ious)), float(np.mean(areas))


def rot_to_quat(R):
    m = R.cpu().numpy() if torch.is_tensor(R) else R
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-3:
        q = [w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w),
             (m[1, 0] - m[0, 1]) / (4 * w)]
    else:  # fall back to scipy-free general case via eigen decomposition
        K = np.array([[m[0, 0] - m[1, 1] - m[2, 2], m[1, 0] + m[0, 1], m[2, 0] + m[0, 2],
                       m[2, 1] - m[1, 2]],
                      [m[1, 0] + m[0, 1], m[1, 1] - m[0, 0] - m[2, 2], m[2, 1] + m[1, 2],
                       m[0, 2] - m[2, 0]],
                      [m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], m[2, 2] - m[0, 0] - m[1, 1],
                       m[1, 0] - m[0, 1]],
                      [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1],
                       m[0, 0] + m[1, 1] + m[2, 2]]]) / 3
        v = np.linalg.eigh(K)[1][:, -1]
        q = [v[3], v[0], v[1], v[2]]
    return torch.tensor(q, dtype=torch.float32, device=DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="COLMAP model per run")
    ap.add_argument("--loops", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-inliers", type=int, default=40)
    ap.add_argument("--thr", type=float, default=0.06, help="RANSAC 3D threshold (obj radii)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [Run(p) for p in a.runs]
    cams = [load_model(m) for m in a.models]
    cam_full = cams[0][0]
    scale = runs[0].ck["K"][0] / cam_full[0]
    with open(f"{a.loops}/pairs.json") as fh:
        pairs = [p for p in json.load(fh) if p["inliers"] >= a.min_inliers]

    def links(i, j):
        out = []
        for p in pairs:
            for x, y, flip in ((p["a"], p["b"], False), (p["b"], p["a"], True)):
                if x in runs[i].idx and y in runs[j].idx:
                    f = f"{a.loops}/matches/{p['a'][:-4]}__{p['b'][:-4]}.npz"
                    if os.path.exists(f):
                        out.append((x, y, f, flip))
        return out

    # S[k] maps run k's normalised world -> reference (run 0) normalised world
    S = {0: (1.0, np.eye(3), np.zeros(3))}
    report = {}
    while len(S) < len(runs):
        cand = [(len(links(j, k)), k, j) for k in range(len(runs)) if k not in S for j in S]
        n, k, j = max(cand)
        if n == 0:
            print("no links left for", [a.runs[k] for k in range(len(runs)) if k not in S])
            break
        src, dst = [], []
        for x, y, f, flip in links(j, k):  # x in run j, y in run k
            d = np.load(f)
            kx, ky = (d["k1"], d["k0"]) if flip else (d["k0"], d["k1"])
            Xj = backproject(runs[j], runs[j].idx[x], to_half_undist(kx, cam_full, scale))
            Xk = backproject(runs[k], runs[k].idx[y], to_half_undist(ky, cam_full, scale))
            ok = ~np.isnan(Xj).any(1) & ~np.isnan(Xk).any(1)
            src.append(Xk[ok])
            dst.append(Xj[ok])
        src, dst = np.concatenate(src), np.concatenate(dst)
        s, R, t, inl, res = ransac_sim3(src, dst, a.thr)
        # compose with j -> reference
        sj, Rj, tj = S[j]
        S[k] = (sj * s, Rj @ R, sj * Rj @ t + tj)
        iou_al, area = silhouette_iou(runs[0], runs[k], S[k], a.masks, cam_full, scale)
        iou_id, _ = silhouette_iou(runs[0], runs[k], (1.0, np.eye(3), np.zeros(3)), a.masks,
                                   cam_full, scale)
        rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        report[a.runs[k]] = {"linked_to": a.runs[j], "pairs": n, "points": len(src),
                             "inliers": int(inl.sum()), "median_res": float(np.median(res)),
                             "scale": float(s), "rot_deg": rot_deg,
                             "iou_ref_splat_from_aligned_cams": iou_al,
                             "iou_unaligned": iou_id, "mask_area": area}
        print(json.dumps({a.runs[k]: report[a.runs[k]]}), flush=True)

    # --------- joint COLMAP TXT model in run 0's ORIGINAL COLMAP world
    c0, rad0 = runs[0].ck["c0"], runs[0].ck["rad"]
    lines_img, pid, n_img = [], 1, 1
    pts_out = []
    for k, run in enumerate(runs):
        if k not in S:
            continue
        s, Rs, ts = S[k]
        _, poses, pts, err, trk = cams[k]
        ck, rk = run.ck["c0"], run.ck["rad"]
        # COLMAP_k X_k -> COLMAP_0:  X0 = rad0 * (s Rs ((X_k - ck)/rk) + ts) + c0
        sig = rad0 * s / rk
        Q = Rs
        tau = rad0 * ts + c0 - sig * Q @ ck
        for n in run.ck["names"]:
            q, t = poses[n]
            Rb = qvec2rot(q)
            Rn = Rb @ Q.T
            tn = sig * t - Rn @ tau
            qn = rot_to_quat(Rn).cpu().numpy()
            lines_img.append(f"{n_img} {' '.join(f'{v:.9f}' for v in qn)} "
                             f"{' '.join(f'{v:.9f}' for v in tn)} 1 {n}\n\n")
            n_img += 1
        good = (err < 2.0) & (trk >= 3)
        P = pts[good] @ (sig * Q).T + tau
        for X in P:
            pts_out.append(f"{pid} {X[0]:.6f} {X[1]:.6f} {X[2]:.6f} 128 128 128 1.0 "
                           "1 0 1 0 1 0\n")  # dummy track: this model is for training only
            pid += 1
    w, h, p = cam_full
    with open(f"{a.out}/cameras.txt", "w") as fh:
        fh.write(f"1 OPENCV {w} {h} {' '.join(repr(v) for v in p)}\n")
    with open(f"{a.out}/images.txt", "w") as fh:
        fh.writelines(lines_img)
    with open(f"{a.out}/points3D.txt", "w") as fh:
        fh.writelines(pts_out)
    with open(f"{a.out}/align_report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"joint model: {n_img - 1} images, {pid - 1} points -> {a.out}")


if __name__ == "__main__":
    main()
