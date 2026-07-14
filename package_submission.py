#!/usr/bin/env python3
"""Dong goi submission: nen anh cho vua 350MB + zip + kiem tra du anh.

Usage:
  package_submission.py --stage <stage_dir> --poses-root <private_set1> \
      --out <zip_path> [--mode pal256|orig] [--budget-mb 340]

- stage_dir chua <scene>/<image_name>.png (output cua render_test_poses.py)
- kiem tra moi scene du dung so anh theo test_poses.csv (ten khop)
- nen (pal256 = palette 256 mau, lossy nhe) roi zip
"""
import argparse, os, csv, io, zipfile, sys
from PIL import Image

def expected_rows(poses_csv):
    """tra ve list (stem, ten_file_nop) theo image_name trong CSV."""
    with open(poses_csv) as f:
        out = []
        for r in csv.DictReader(f):
            img = r["image_name"]
            out.append((os.path.splitext(img)[0], img))   # (stem de tim file render, ten nop = image_name nguyen van)
        return out

def compress_bytes(path, mode):
    im = Image.open(path).convert("RGB")
    b = io.BytesIO()
    if mode == "orig":
        im.save(b, "PNG", optimize=True, compress_level=9)
    elif mode == "pal256":
        im.quantize(colors=256, method=Image.FASTOCTREE,
                    dither=Image.FLOYDSTEINBERG).save(b, "PNG", optimize=True)
    elif mode.startswith("jpg"):
        q = int(mode[3:]) if mode[3:] else 95   # vd jpg95, jpg97
        im.save(b, "JPEG", quality=q, subsampling=0, optimize=True)  # 4:4:4 chat luong cao
    else:
        raise ValueError(mode)
    return b.getvalue()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--poses-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="jpg95", help="jpg95 | jpg97 | pal256 | orig")
    ap.add_argument("--budget-mb", type=float, default=340.0)
    args = ap.parse_args()

    scenes = sorted(d for d in os.listdir(args.stage)
                    if os.path.isdir(os.path.join(args.stage, d)))
    print(f"scenes: {scenes}")
    total = 0; problems = []
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as zf:
        for s in scenes:
            poses = os.path.join(args.poses_root, s, "test", "test_poses.csv")
            exp = expected_rows(poses)
            sdir = os.path.join(args.stage, s)
            have = {os.path.splitext(f)[0] for f in os.listdir(sdir)}
            miss = [fname for stem, fname in exp if stem not in have]
            if miss:
                problems.append(f"{s}: THIEU {len(miss)} anh (vd {miss[:2]})")
            ssz = 0
            for stem, fname in exp:
                src = os.path.join(sdir, stem + ".png")
                if not os.path.exists(src):
                    continue
                data = compress_bytes(src, args.mode)
                zf.writestr(f"{s}/{fname}", data)   # ten nop = image_name nguyen van (giu .JPG)
                ssz += len(data); total += len(data)
            print(f"  {s}: {len(exp)} anh, {ssz/1e6:6.1f} MB")
    mb = total/1e6
    print(f"\nTONG: {mb:.1f} MB (budget {args.budget_mb})  mode={args.mode}")
    print(f"ZIP: {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB tren dia)")
    if problems:
        print("\n!!! VAN DE:"); [print("  -", p) for p in problems]; sys.exit(2)
    if mb > args.budget_mb:
        print(f"\n!!! VUOT BUDGET {args.budget_mb}MB -> can nen manh hon"); sys.exit(3)
    print("\nOK: du anh, trong budget.")

if __name__ == "__main__":
    main()
