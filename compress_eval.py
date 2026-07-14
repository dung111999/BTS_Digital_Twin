#!/usr/bin/env python3
"""Nen thu muc render o vai muc, eval Score vs GT + tong size.
Usage: compress_eval.py <render_dir> <gt_dir>"""
import os, sys, glob, io
import numpy as np
from PIL import Image
import torch, lpips as lpips_lib
from skimage.metrics import structural_similarity as ssim_fn

render_dir, gt_dir = sys.argv[1], sys.argv[2]
PMAX = 30.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
lp = lpips_lib.LPIPS(net="alex").to(dev).eval()

def stem(p): return os.path.splitext(os.path.basename(p))[0].lower()
gt = {stem(p): p for p in glob.glob(gt_dir+"/*")}

def load(p, size=None):
    im = Image.open(p).convert("RGB")
    if size and im.size != size: im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float32)/255.0

def compress(im, mode):
    """tra ve (PIL_image_da_giai_nen, so_byte)."""
    b = io.BytesIO()
    if mode == "orig":
        im.save(b, "PNG", optimize=True, compress_level=9)
    elif mode == "pal256":
        im.quantize(colors=256, method=Image.FASTOCTREE, dither=Image.FLOYDSTEINBERG).save(b, "PNG", optimize=True)
    elif mode == "post6":
        arr = np.asarray(im).astype(np.uint8) & 0b11111100
        Image.fromarray(arr).save(b, "PNG", optimize=True, compress_level=9)
    n = b.tell(); b.seek(0)
    return Image.open(b).convert("RGB"), n

modes = ["orig", "post6", "pal256"]
res = {m: {"psnr":[], "ssim":[], "lpips":[], "bytes":0} for m in modes}
files = [p for p in glob.glob(render_dir+"/*.png") if stem(p) in gt]
with torch.no_grad():
    for p in files:
        g = load(gt[stem(p)]); h,w = g.shape[:2]
        base = Image.open(p).convert("RGB")
        for m in modes:
            cim, nb = compress(base, m)
            pr = np.asarray(cim.resize((w,h), Image.LANCZOS) if cim.size!=(w,h) else cim).astype(np.float32)/255.0
            mse = np.mean((pr-g)**2); psnr = 100 if mse<1e-10 else 10*np.log10(1/mse)
            ss = ssim_fn(g, pr, channel_axis=2, data_range=1.0)
            tg = torch.from_numpy(g).permute(2,0,1)[None].to(dev)*2-1
            tp = torch.from_numpy(pr).permute(2,0,1)[None].to(dev)*2-1
            l = lp(tp, tg).item()
            res[m]["psnr"].append(psnr); res[m]["ssim"].append(ss); res[m]["lpips"].append(l); res[m]["bytes"]+=nb

n = len(files)
print(f"\n{n} anh | budget/anh (350MB/434) = 806 KB\n")
print(f"{'mode':8} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} {'Score':>8} {'KB/anh':>8} {'x434(MB)':>9}")
for m in modes:
    r = res[m]; P=np.mean(r["psnr"]); S=np.mean(r["ssim"]); L=np.mean(r["lpips"])
    pn=min(max(P/PMAX,0),1); score=0.4*(1-L)+0.3*S+0.3*pn
    kb = r["bytes"]/n/1024; mb434 = r["bytes"]/n*434/1e6
    print(f"{m:8} {P:7.2f} {S:7.4f} {L:7.4f} {score:8.5f} {kb:8.1f} {mb434:9.1f}")
