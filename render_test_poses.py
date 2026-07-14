#!/usr/bin/env python3
"""
Render ảnh RGB tại các pose trong test_poses.csv từ model 3DGS đã train.
Dựng camera GIỐNG readColmapCameras: R = qvec2rotmat(q).T, T = tvec (COLMAP world->cam).

Chạy TỪ THƯ MỤC repo gaussian-splatting (để import scene/, gaussian_renderer/...).

    python render_test_poses.py \
        --model <output_dir hoac point_cloud.ply> \
        --poses <scene>/test/test_poses.csv \
        --out   <out_dir> [--sh-degree 3] [--white-bg]
"""
import argparse, os, csv, math
from types import SimpleNamespace
import numpy as np
import torch

def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y+z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x+z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x+y*y)],
    ], dtype=np.float64)

def find_ply(model):
    if model.endswith(".ply"):
        return model
    pcdir = os.path.join(model, "point_cloud")
    if os.path.isdir(pcdir):
        iters = [d for d in os.listdir(pcdir) if d.startswith("iteration_")]
        if iters:
            best = max(iters, key=lambda s: int(s.split("_")[1]))
            return os.path.join(pcdir, best, "point_cloud.ply")
    raise FileNotFoundError(f"Khong tim thay point_cloud.ply trong {model}")

class Cam:
    """Camera tối giản đủ cho gaussian_renderer.render."""
    def __init__(self, R, T, fovx, fovy, W, H):
        from utils.graphics_utils import getWorld2View2, getProjectionMatrix
        self.FoVx, self.FoVy = fovx, fovy
        self.image_width, self.image_height = int(W), int(H)
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        proj = getProjectionMatrix(self.znear, self.zfar, fovx, fovy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--white-bg", action="store_true")
    ap.add_argument("--keep-ext", action="store_true",
                    help="giu nguyen ten file trong CSV; mac dinh doi sang .png")
    args = ap.parse_args()

    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    import torchvision

    os.makedirs(args.out, exist_ok=True)
    ply = find_ply(args.model)
    print("Loading:", ply)
    gaussians = GaussianModel(args.sh_degree)
    gaussians.load_ply(ply)          # tu set active_sh_degree = max
    print("num gaussians:", gaussians.get_xyz.shape[0])

    bg = torch.tensor([1,1,1] if args.white_bg else [0,0,0],
                      dtype=torch.float32, device="cuda")
    pipe = SimpleNamespace(debug=False, antialiasing=False,
                           convert_SHs_python=False, compute_cov3D_python=False)

    with open(args.poses) as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} poses")

    from utils.graphics_utils import focal2fov
    n = 0
    with torch.no_grad():
        for r in rows:
            q = [float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])]
            T = np.array([float(r["tx"]), float(r["ty"]), float(r["tz"])], dtype=np.float64)
            R = qvec2rotmat(q).T
            W, H = int(r["width"]), int(r["height"])
            fx, fy = float(r["fx"]), float(r["fy"])
            cam = Cam(R, T, focal2fov(fx, W), focal2fov(fy, H), W, H)
            img = render(cam, gaussians, pipe, bg)["render"].clamp(0.0, 1.0)
            name = r["image_name"]
            if not args.keep_ext:
                name = os.path.splitext(name)[0] + ".png"
            torchvision.utils.save_image(img, os.path.join(args.out, name))
            n += 1
    print(f"DONE: rendered {n} images -> {args.out}")

if __name__ == "__main__":
    main()
