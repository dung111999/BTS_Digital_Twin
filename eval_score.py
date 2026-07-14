#!/usr/bin/env python3
"""
Eval theo đúng công thức Score của VAR 2026:
    Score = 0.4*(1 - LPIPS) + 0.3*SSIM + 0.3*PSNR_norm
    PSNR_norm = clamp(PSNR / PSNR_MAX, 0, 1)
Điểm cuối = trung bình toàn bộ ảnh (rồi trung bình các scene ở cấp ngoài).

Cách dùng:
    python eval_score.py --pred <thu_muc_anh_render> --gt <thu_muc_anh_gt> \
        [--psnr-max 30] [--lpips-net alex] [--csv out.csv]

Ghép cặp ảnh theo TÊN FILE (bỏ qua phần mở rộng). pred có thể .png, gt có thể .JPG.
"""
import argparse, os, sys, glob
import numpy as np
from PIL import Image

def load_img(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0

def stem(p):
    return os.path.splitext(os.path.basename(p))[0].lower()

def index_dir(d):
    out = {}
    for p in glob.glob(os.path.join(d, "*")):
        if os.path.isfile(p):
            out.setdefault(stem(p), p)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--psnr-max", type=float, default=30.0,
                    help="PSNR_MAX để chuẩn hoá (BTC chọn trước, chưa biết chính xác)")
    ap.add_argument("--lpips-net", default="alex", choices=["alex", "vgg"])
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    import torch
    import lpips as lpips_lib
    from skimage.metrics import structural_similarity as ssim_fn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_model = lpips_lib.LPIPS(net=args.lpips_net).to(device).eval()

    pred_idx = index_dir(args.pred)
    gt_idx = index_dir(args.gt)
    keys = sorted(set(pred_idx) & set(gt_idx))
    missing_pred = sorted(set(gt_idx) - set(pred_idx))
    if not keys:
        print("!! Không ghép được ảnh nào giữa pred và gt", file=sys.stderr)
        sys.exit(1)
    if missing_pred:
        print(f"!! Thiếu {len(missing_pred)} ảnh trong pred (vd: {missing_pred[:3]})")

    rows = []
    with torch.no_grad():
        for k in keys:
            gt = load_img(gt_idx[k])
            h, w = gt.shape[:2]
            pr = load_img(pred_idx[k], size=(w, h))
            mse = np.mean((pr - gt) ** 2)
            psnr = 100.0 if mse < 1e-10 else 10.0 * np.log10(1.0 / mse)
            ssim = ssim_fn(gt, pr, channel_axis=2, data_range=1.0)
            t_gt = torch.from_numpy(gt).permute(2,0,1).unsqueeze(0).to(device) * 2 - 1
            t_pr = torch.from_numpy(pr).permute(2,0,1).unsqueeze(0).to(device) * 2 - 1
            lp = lpips_model(t_pr, t_gt).item()
            psnr_norm = min(max(psnr / args.psnr_max, 0.0), 1.0)
            score = 0.4*(1-lp) + 0.3*ssim + 0.3*psnr_norm
            rows.append((k, psnr, ssim, lp, psnr_norm, score))

    arr = np.array([[r[1],r[2],r[3],r[4],r[5]] for r in rows])
    m = arr.mean(0)
    print(f"\n== {len(rows)} ảnh | lpips-net={args.lpips_net} | psnr_max={args.psnr_max} ==")
    print(f"PSNR     : {m[0]:.3f}")
    print(f"SSIM     : {m[1]:.4f}")
    print(f"LPIPS    : {m[2]:.4f}")
    print(f"PSNRnorm : {m[3]:.4f}")
    print(f"SCORE    : {m[4]:.5f}")
    if missing_pred:
        print(f"(cảnh báo: thiếu {len(missing_pred)} ảnh -> điểm thật sẽ bị phạt)")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["image","psnr","ssim","lpips","psnr_norm","score"])
            wr.writerows(rows)
        print(f"-> đã ghi {args.csv}")

if __name__ == "__main__":
    main()
