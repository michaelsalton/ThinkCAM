"""Grayscale 3D Gaussian splatting with per-frame pose refinement and a silhouette loss,
for static-camera object takes (docs/todo/26-12-08_StaticCamSplat.md §7.12).

Why not Event-3DGS / vanilla 3DGS here:
  * COLMAP poses drift slowly inside a fragment; a splat trained on drifting poses blurs.
    We learn a small SE(3) correction per frame. The installed rasterizer has no camera
    gradients, so we move the Gaussians into each (corrected) camera frame ourselves and
    rasterize with an identity view matrix: gradients reach the correction through the
    Gaussian means / rotations.
  * The 12 deg lens makes depth weakly observed. The event-density mask is a silhouette
    of the object in every frame; penalising rendered alpha outside the mask (and
    missing alpha in its eroded core) carves the shape like a visual hull.
  * E2VID tone flickers from frame to frame: a per-frame gain/bias absorbs it.

Usage (phase1 env: torch, opencv, diff_gaussian_rasterization, simple_knn):
  python -m pipeline.splat_posopt --model <colmap model dir (bin or txt)> \
      --frames work/static_flower02/e2vid_dense/frames \
      --masks work/static_flower02/masks_dense --out work/static_flower02/posopt_f0
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from simple_knn._C import distCUDA2

DEV = "cuda"


# ----------------------------------------------------------------------------- COLMAP io
def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_model(path):
    """Return camera params (OPENCV), {name: (qvec, t)}, points (N,3), point errors, track lens."""
    if not os.path.exists(f"{path}/images.txt"):
        tmp = tempfile.mkdtemp()
        subprocess.run(["colmap", "model_converter", "--input_path", path, "--output_path", tmp,
                        "--output_type", "TXT"], check=True, capture_output=True)
        path = tmp
    with open(f"{path}/cameras.txt") as f:
        cam = next(ln.split() for ln in f if ln.strip() and not ln.startswith("#"))
    assert cam[1] == "OPENCV", cam[1]
    w, h = int(cam[2]), int(cam[3])
    p = [float(v) for v in cam[4:]]
    with open(f"{path}/images.txt") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    poses = {}
    for head in lines[::2]:
        s = head.split()
        poses[s[9]] = (np.array(s[1:5], float), np.array(s[5:8], float))
    pts, err, trk = [], [], []
    with open(f"{path}/points3D.txt") as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            s = ln.split()
            pts.append([float(v) for v in s[1:4]])
            err.append(float(s[7]))
            trk.append((len(s) - 8) // 2)
    return (w, h, p), poses, np.array(pts), np.array(err), np.array(trk)


# ----------------------------------------------------------------------------- maths
def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def axis_angle_quat(w):
    th = w.norm().clamp_min(1e-12)
    half = 0.5 * th
    return torch.cat([torch.cos(half)[None], torch.sin(half) / th * w])


def quat_rot(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])])


def ssim(a, b):
    """a, b: (1,1,H,W). Standard 11x11 gaussian-window SSIM, mean over the image."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    win = (g[:, None] @ g[None, :])[None, None]
    mu_a, mu_b = F.conv2d(a, win, padding=5), F.conv2d(b, win, padding=5)
    saa = F.conv2d(a * a, win, padding=5) - mu_a ** 2
    sbb = F.conv2d(b * b, win, padding=5) - mu_b ** 2
    sab = F.conv2d(a * b, win, padding=5) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * sab + c2)) /
            ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))).mean()


# ----------------------------------------------------------------------------- data
class Frames:
    def __init__(self, names, frames_dir, masks_dir, cam, scale, core_erode):
        w, h, p = cam
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        mx, my = cv2.initUndistortRectifyMap(K, np.array([k1, k2, p1, p2]), None, K, (w, h),
                                             cv2.CV_32FC1)
        self.W, self.H = round(w * scale), round(h * scale)
        self.fx, self.fy = fx * scale, fy * scale
        self.cx, self.cy = (cx + 0.5) * scale - 0.5, (cy + 0.5) * scale - 0.5
        img, msk = [], []
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core_erode + 1,) * 2)
        for n in names:
            im = cv2.imread(f"{frames_dir}/{n}", cv2.IMREAD_GRAYSCALE)
            m = cv2.imread(f"{masks_dir}/{n}.png", cv2.IMREAD_GRAYSCALE)
            im = cv2.resize(cv2.remap(im, mx, my, cv2.INTER_LINEAR), (self.W, self.H),
                            interpolation=cv2.INTER_AREA)
            m = cv2.resize(cv2.remap(m, mx, my, cv2.INTER_NEAREST), (self.W, self.H),
                           interpolation=cv2.INTER_NEAREST) > 127
            core = cv2.erode(m.astype(np.uint8), ker) > 0
            img.append(im)
            msk.append(m.astype(np.uint8) + core.astype(np.uint8))  # 0 out, 1 mask, 2 core
        self.img = torch.from_numpy(np.stack(img)).to(DEV)
        self.msk = torch.from_numpy(np.stack(msk)).to(DEV)

    def get(self, i):
        m = self.msk[i]
        return self.img[i].float() / 255.0, m >= 1, m == 2, m == 0

    def raster(self, bg):
        W, H = self.W, self.H
        zn, zf = 0.05, 1000.0
        P = torch.zeros(4, 4, device=DEV)
        P[0, 0], P[1, 1] = 2 * self.fx / W, 2 * self.fy / H
        P[0, 2], P[1, 2] = (2 * self.cx + 1) / W - 1, (2 * self.cy + 1) / H - 1
        P[2, 2], P[2, 3], P[3, 2] = zf / (zf - zn), -zf * zn / (zf - zn), 1.0
        s = GaussianRasterizationSettings(
            image_height=H, image_width=W, tanfovx=W / (2 * self.fx), tanfovy=H / (2 * self.fy),
            bg=bg, scale_modifier=1.0, viewmatrix=torch.eye(4, device=DEV),
            projmatrix=P.T.contiguous(), sh_degree=0, campos=torch.zeros(3, device=DEV),
            prefiltered=False, debug=False, antialiasing=False)
        return GaussianRasterizer(raster_settings=s)


# ----------------------------------------------------------------------------- model
class Splats:
    KEYS = ("xyz", "log_s", "quat", "opa", "col")

    def __init__(self, xyz):
        n = len(xyz)
        d2 = distCUDA2(xyz).clamp_min(1e-10)
        self.p = {
            "xyz": xyz.clone(),
            "log_s": torch.log(torch.sqrt(d2))[:, None].repeat(1, 3),
            "quat": torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(n, 1),
            "opa": torch.full((n, 1), math.log(0.1 / 0.9), device=DEV),
            "col": torch.zeros(n, 1, device=DEV),
        }
        for v in self.p.values():
            v.requires_grad_(True)

    def __len__(self):
        return len(self.p["xyz"])


def make_optim(sp, lr):
    return torch.optim.Adam([{"params": [sp.p[k]], "lr": lr[k], "name": k} for k in sp.KEYS],
                            eps=1e-15)


def optim_edit(opt, sp, fn):
    """Apply fn(tensor)->tensor to every Gaussian param and its Adam moments."""
    for g in opt.param_groups:
        k = g["name"]
        old = g["params"][0]
        st = opt.state.pop(old, None)
        new = fn(old.detach()).requires_grad_(True)
        if st is not None:
            st["exp_avg"] = fn(st["exp_avg"])
            st["exp_avg_sq"] = fn(st["exp_avg_sq"])
            opt.state[new] = st
        g["params"][0] = new
        sp.p[k] = new


# ----------------------------------------------------------------------------- render
def render(sp, rast, R, t, dq, dw, dt):
    """R,t: base world->cam; dq: its quaternion (w,x,y,z); dw, dt: per-frame correction
    (axis-angle, translation) applied in camera space."""
    qd = axis_angle_quat(dw)
    Rd = quat_rot(qd)
    Rc = Rd @ R
    tc = Rd @ t + dt
    xyz = sp.p["xyz"] @ Rc.T + tc
    q = quat_mul(quat_mul(qd, dq).expand(len(sp), 4), F.normalize(sp.p["quat"], dim=-1))
    m2d = torch.zeros_like(xyz, requires_grad=True)
    c = torch.sigmoid(sp.p["col"])
    colors = torch.cat([c, torch.ones_like(c), torch.zeros_like(c)], 1)
    out, radii, _ = rast(means3D=xyz, means2D=m2d, shs=None, colors_precomp=colors,
                         opacities=torch.sigmoid(sp.p["opa"]), scales=torch.exp(sp.p["log_s"]),
                         rotations=q, cov3D_precomp=None)
    return out[0], out[1], m2d, radii


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--holdout", type=int, default=8, help="every k-th frame is held out")
    ap.add_argument("--start", type=int, default=0, help="first frame (sorted) to use")
    ap.add_argument("--count", type=int, default=0, help="number of frames (0 = all)")
    ap.add_argument("--no-pose-opt", action="store_true")
    ap.add_argument("--w-sil", type=float, default=0.2)
    ap.add_argument("--w-smooth", type=float, default=10.0)
    ap.add_argument("--core-erode", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)

    cam, poses, pts, err, trk = load_model(a.model)
    names = sorted(poses)
    names = names[a.start:a.start + a.count] if a.count else names[a.start:]
    # normalise the world: object centre at origin, object radius (p90) = 1
    good = (err < 2.0) & (trk >= 3)
    P = pts[good]
    c0 = np.median(P, 0)
    rad = np.percentile(np.linalg.norm(P - c0, axis=1), 90)
    P = (P - c0) / rad
    P = P[np.linalg.norm(P, axis=1) < 1.5]
    Rs, ts, dqs = [], [], []
    for n in names:
        q, t = poses[n]
        R = qvec2rot(q)
        Rs.append(R)
        ts.append((t + R @ c0) / rad)
        dqs.append(q / np.linalg.norm(q))
    Rs = torch.tensor(np.array(Rs), dtype=torch.float32, device=DEV)
    ts = torch.tensor(np.array(ts), dtype=torch.float32, device=DEV)
    dqs = torch.tensor(np.array(dqs), dtype=torch.float32, device=DEV)
    cam_dist = float(torch.linalg.norm(-(Rs.transpose(1, 2) @ ts[..., None])[..., 0], dim=1)
                     .median())
    print(f"{len(names)} frames, {len(P)} init points, camera distance {cam_dist:.1f} "
          f"object radii", flush=True)

    t0 = time.time()
    fr = Frames(names, a.frames, a.masks, cam, a.scale, a.core_erode)
    print(f"loaded frames {fr.W}x{fr.H} in {time.time() - t0:.0f}s", flush=True)
    rast = fr.raster(torch.zeros(3, device=DEV))

    nF = len(names)
    is_test = np.zeros(nF, bool)
    if a.holdout:
        is_test[::a.holdout] = True
    train_ids = np.flatnonzero(~is_test)

    sp = Splats(torch.tensor(P, dtype=torch.float32, device=DEV))
    lr = {"xyz": 1.6e-4, "log_s": 5e-3, "quat": 1e-3, "opa": 2.5e-2, "col": 1e-2}
    opt = make_optim(sp, lr)
    dw = torch.zeros(nF, 3, device=DEV, requires_grad=True)
    dt = torch.zeros(nF, 3, device=DEV, requires_grad=True)
    tone = torch.zeros(nF, 2, device=DEV, requires_grad=True)  # log gain, bias
    pose_opt = torch.optim.Adam([{"params": [dw], "lr": 2e-4}, {"params": [dt], "lr": 2e-4}])
    tone_opt = torch.optim.Adam([tone], lr=1e-3)

    grad_acc = torch.zeros(len(sp), device=DEV)
    cnt = torch.zeros(len(sp), device=DEV)
    pose_start = 1000
    dens_from, dens_until, dens_every, reset_every = 500, a.iters // 2, 100, 3000
    log = []
    t0 = time.time()
    for it in range(1, a.iters + 1):
        f = a.iters
        opt.param_groups[0]["lr"] = lr["xyz"] * (0.01 ** (it / f))
        for g in pose_opt.param_groups:
            g["lr"] = 2e-4 * (0.05 ** (it / f))
        i = int(np.random.choice(train_ids))
        gt, m, core, outside = fr.get(i)
        img, alpha, m2d, radii = render(sp, rast, Rs[i], ts[i], dqs[i], dw[i], dt[i])
        pred = torch.exp(tone[i, 0]) * img + tone[i, 1]
        mf = m.float()
        l1 = ((pred - gt).abs() * mf).sum() / mf.sum()
        ss = 1 - ssim((pred * mf)[None, None], (gt * mf)[None, None])
        sil = alpha[outside].mean() + (1 - alpha[core]).mean()
        loss = 0.8 * l1 + 0.2 * ss + a.w_sil * sil
        if not a.no_pose_opt and a.w_smooth > 0:
            # drift is slow: neighbouring frames should need nearly the same correction
            loss = loss + a.w_smooth * ((dw[1:] - dw[:-1]).pow(2).sum(1).mean()
                                        + (dt[1:] - dt[:-1]).pow(2).sum(1).mean())
        loss.backward()

        with torch.no_grad():
            vis = radii > 0
            if it < dens_until:
                grad_acc[vis] += m2d.grad[vis, :2].norm(dim=-1)
                cnt[vis] += 1
            if dens_from <= it < dens_until and it % dens_every == 0:
                avg = grad_acc / cnt.clamp_min(1)
                smax = torch.exp(sp.p["log_s"]).max(1).values
                sel = avg > 2e-4
                clone = sel & (smax <= 0.02)
                split = sel & (smax > 0.02)
                n0 = len(sp)
                # split: two children sampled inside the parent, scaled down by 1.6
                if split.any():
                    ps = {k: sp.p[k][split] for k in sp.KEYS}
                    s = torch.exp(ps["log_s"]).repeat(2, 1)
                    Rq = torch.stack([quat_rot(q) for q in F.normalize(ps["quat"], dim=-1)])
                    off = (Rq.repeat(2, 1, 1) @ (torch.randn_like(s) * s)[..., None])[..., 0]
                    new = {"xyz": ps["xyz"].repeat(2, 1) + off,
                           "log_s": torch.log(s / 1.6),
                           "quat": ps["quat"].repeat(2, 1), "opa": ps["opa"].repeat(2, 1),
                           "col": ps["col"].repeat(2, 1)}
                else:
                    new = {k: sp.p[k][:0] for k in sp.KEYS}
                cl = {k: sp.p[k][clone] for k in sp.KEYS}
                keep = ~split
                add ={k: torch.cat([cl[k], new[k]]) for k in sp.KEYS}
                nadd = len(add["xyz"])
                for g in opt.param_groups:
                    k = g["name"]
                    old = g["params"][0]
                    st = opt.state.pop(old, None)
                    nt = torch.cat([old.detach()[keep], add[k]]).requires_grad_(True)
                    if st is not None:
                        z = torch.zeros_like(add[k])
                        st["exp_avg"] = torch.cat([st["exp_avg"][keep], z])
                        st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"][keep], z])
                        opt.state[nt] = st
                    g["params"][0] = nt
                    sp.p[k] = nt
                # prune transparent / huge
                smax = torch.exp(sp.p["log_s"]).max(1).values
                dead = (torch.sigmoid(sp.p["opa"])[:, 0] < 0.005) | (smax > 0.3)
                optim_edit(opt, sp, lambda x, alive=~dead: x[alive])
                grad_acc = torch.zeros(len(sp), device=DEV)
                cnt = torch.zeros(len(sp), device=DEV)
                if it % 1000 == 0:
                    print(f"  densify {n0} -> {len(sp)} (+{nadd}, -{int(dead.sum())})",
                          flush=True)
            if it < dens_until and it % reset_every == 0:
                # opacity reset: lets the silhouette + photometric loss re-earn opacity,
                # which clears floaters
                sp.p["opa"].clamp_(max=math.log(0.01 / 0.99))
                st = opt.state.get(sp.p["opa"])
                if st:
                    st["exp_avg"].zero_()
                    st["exp_avg_sq"].zero_()
        opt.step()
        opt.zero_grad(set_to_none=True)
        tone_opt.step()
        tone_opt.zero_grad(set_to_none=True)
        if not a.no_pose_opt and it > pose_start:
            pose_opt.step()
        pose_opt.zero_grad(set_to_none=True)
        if it % 1000 == 0:
            rec = {"it": it, "l1": float(l1), "sil": float(sil), "n": len(sp),
                   "rot_corr_deg": float(dw.norm(dim=1).max() * 180 / math.pi),
                   "s": round(time.time() - t0)}
            log.append(rec)
            print(json.dumps(rec), flush=True)

    # ------------------------------------------------------------------ evaluation
    with torch.no_grad():
        # held-out frames get the average correction / tone of their neighbours
        DW, DT, TN = dw.detach().clone(), dt.detach().clone(), tone.detach().clone()
        for i in np.flatnonzero(is_test):
            nb = [j for j in (i - 1, i + 1) if 0 <= j < nF and not is_test[j]]
            DW[i], DT[i], TN[i] = DW[nb].mean(0), DT[nb].mean(0), TN[nb].mean(0)
        res, tiles = [], []
        for i in range(nF):
            gt, m, _, _ = fr.get(i)
            img, alpha, _, _ = render(sp, rast, Rs[i], ts[i], dqs[i], DW[i], DT[i])
            pred = (torch.exp(TN[i, 0]) * img + TN[i, 1]).clamp(0, 1)
            mse = ((pred - gt)[m] ** 2).mean()
            iou = ((alpha > 0.5) & m).sum() / ((alpha > 0.5) | m).sum()
            g, p = gt[m].cpu().numpy(), pred[m].cpu().numpy()
            A = np.stack([p, np.ones_like(p)], 1)
            ab = np.linalg.lstsq(A, g, rcond=None)[0]
            msea = ((A @ ab - g) ** 2).mean()
            res.append((is_test[i], float(-10 * torch.log10(mse)), -10 * np.log10(msea),
                        float(iou), float(np.corrcoef(g, p)[0, 1])))
            if is_test[i] and len(tiles) < 8 and i % (a.holdout * max(1, nF // 64)) == 0:
                tiles.append(torch.cat([gt * m, pred * m], 1))
        r = np.array(res)
        summ = {}
        for h, lab in [(1, "held_out"), (0, "train")]:
            s = r[r[:, 0] == h]
            if len(s):
                summ[lab] = {"n": len(s), "psnr_obj": float(s[:, 1].mean()),
                             "psnr_obj_affine": float(s[:, 2].mean()),
                             "iou": float(s[:, 3].mean()), "corr": float(s[:, 4].mean())}
        summ["gaussians"] = len(sp)
        summ["frames"] = [names[0], names[-1], nF]
        print(json.dumps(summ, indent=1), flush=True)
        if tiles:
            cv2.imwrite(f"{a.out}/heldout_gt_vs_render.png",
                        (torch.cat(tiles, 0).cpu().numpy() * 255).astype(np.uint8))

        torch.save({"p": {k: v.detach() for k, v in sp.p.items()}, "dw": DW, "dt": DT,
                    "tone": TN, "names": names, "R": Rs, "t": ts, "dq": dqs,
                    "is_test": is_test, "c0": c0, "rad": rad,
                    "K": [fr.W, fr.H, fr.fx, fr.fy, fr.cx, fr.cy]}, f"{a.out}/splats.pt")
        with open(f"{a.out}/summary.json", "w") as fh:
            json.dump({"summary": summ, "log": log, "args": vars(a)}, fh, indent=1)
        write_ply(sp, f"{a.out}/splats.ply")


def write_ply(sp, path):
    """Standard 3DGS PLY (SH degree 0), viewable in any splat viewer."""
    xyz = sp.p["xyz"].detach().cpu().numpy()
    n = len(xyz)
    c = torch.sigmoid(sp.p["col"]).detach().cpu().numpy()
    dc = np.repeat((c - 0.5) / 0.28209479177387814, 3, 1)
    cols = [xyz, np.zeros((n, 3)), dc, sp.p["opa"].detach().cpu().numpy(),
            sp.p["log_s"].detach().cpu().numpy(),
            F.normalize(sp.p["quat"], dim=-1).detach().cpu().numpy()]
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate(cols, 1).astype(np.float32)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names)
                 + "end_header\n").encode())
        f.write(data.tobytes())


if __name__ == "__main__":
    main()
