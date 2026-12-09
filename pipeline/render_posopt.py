"""Novel-view renders of a pipeline/splat_posopt.py result.

Spins the reconstructed object about its centre in front of a reference camera (the camera
never moved in the capture, so this is exactly "what if the hand had turned it further"),
around the camera's vertical axis (yaw) and horizontal axis (pitch).

  python -m pipeline.render_posopt --run work/static_flower02/po_f0_posopt [--ref 0.5]
Writes <run>/novel/yaw_*.png, pitch_*.png, strip_yaw.png, strip_pitch.png, spin.gif
"""
import argparse
import math
import os

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline.splat_posopt import (
    DEV,
    Frames,
    Splats,
    axis_angle_quat,
    quat_mul,
    quat_rot,
    render,
)


class _Cam(Frames):
    def __init__(self, K):
        self.W, self.H, self.fx, self.fy, self.cx, self.cy = K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", type=float, default=0.5, help="reference frame, fraction of take")
    ap.add_argument("--frames", default="work/static_flower02/e2vid_dense/frames")
    a = ap.parse_args()
    ck = torch.load(f"{a.run}/splats.pt", weights_only=False)
    sp = Splats.__new__(Splats)
    sp.p = ck["p"]
    cam = _Cam(ck["K"])
    rast = cam.raster(torch.zeros(3, device=DEV))
    i = int(a.ref * (len(ck["names"]) - 1))
    R, t, dq, dw, dt = ck["R"][i], ck["t"][i], ck["dq"][i], ck["dw"][i], ck["dt"][i]
    gain, bias = math.exp(float(ck["tone"][i, 0])), float(ck["tone"][i, 1])
    # world axes matching the reference camera's image axes (after its correction)
    Rc = quat_rot(axis_angle_quat(dw)) @ R
    axes = {"yaw": Rc[1], "pitch": Rc[0]}
    out = f"{a.run}/novel"
    os.makedirs(out, exist_ok=True)
    xyz0, q0 = sp.p["xyz"].clone(), sp.p["quat"].clone()

    def shot(axis, deg):
        w = axes[axis] * math.radians(deg)
        qa = axis_angle_quat(w)
        sp.p["xyz"] = xyz0 @ quat_rot(qa).T
        sp.p["quat"] = quat_mul(qa.expand(len(q0), 4), torch.nn.functional.normalize(q0, dim=-1))
        img, _, _, _ = render(sp, rast, R, t, dq, dw, dt)
        return ((gain * img + bias).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

    with torch.no_grad():
        gt = cv2.imread(f"{a.frames}/{ck['names'][i]}", cv2.IMREAD_GRAYSCALE)
        for axis in axes:
            tiles = []
            for deg in (-90, -60, -30, 0, 30, 60, 90):
                im = shot(axis, deg)
                cv2.imwrite(f"{out}/{axis}_{deg:+04d}.png", im)
                tiles.append(cv2.putText(im.copy(), f"{axis} {deg:+d}", (10, 30),
                                         cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2))
            cv2.imwrite(f"{out}/strip_{axis}.png", np.concatenate(tiles, 1))
        frames = [Image.fromarray(shot("yaw", d)) for d in range(0, 360, 4)]
        frames[0].save(f"{out}/spin.gif", save_all=True, append_images=frames[1:], duration=50,
                       loop=0)
        cv2.imwrite(f"{out}/ref_gt.png", cv2.resize(gt, (cam.W, cam.H)))
    print("wrote", out, "ref", ck["names"][i])


if __name__ == "__main__":
    main()
