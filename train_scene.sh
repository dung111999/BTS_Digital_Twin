#!/usr/bin/env bash
# Train 3DGS 1 scene.  Usage: train_scene.sh <scene_dir> <out_dir> [iters]
# <scene_dir> phai chua train/images va train/sparse/0
set -e
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export PATH="$CUDA_HOME/bin:$PATH"
cd "$HOME/gaussian-splatting"

SCENE="$1"; OUT="$2"; ITERS="${3:-30000}"
SRC="$SCENE/train"
[ -d "$SRC/images" ] || { echo "ERR: $SRC/images khong ton tai"; exit 1; }
[ -d "$SRC/sparse/0" ] || { echo "ERR: $SRC/sparse/0 khong ton tai"; exit 1; }

echo "=== TRAIN: $SRC -> $OUT ($ITERS iters) ==="
# Khong --eval: tap test (test_poses.csv) da tach rieng, train tren TOAN BO train/images.
python train.py -s "$SRC" -m "$OUT" -r 1 \
  --iterations "$ITERS" \
  --save_iterations "$ITERS" \
  --test_iterations "$ITERS" 2>&1 | tail -40
echo "=== TRAIN DONE ==="
