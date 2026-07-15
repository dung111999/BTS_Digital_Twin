#!/usr/bin/env bash
# Train (CAPPED densification) + render 7 scene con lai (HCM0249 da xong uncapped).
# Cap Gaussian de tranh phinh VRAM + chay nhanh. Tag q30k (chung stage voi HCM0249).
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$HOME/gaussian-splatting:$PYTHONPATH"
cd "$HOME/gaussian-splatting"

ITERS=15000
TAG=q30k
P=/mnt/e/DungPT/VAI_NVS_DATA/phase1/private_set1
SC=/mnt/e/DungPT/var2026/scripts
OUTM="$HOME/outputs_private/$TAG"
STAGE="$HOME/submission_stage/$TAG"
mkdir -p "$OUTM" "$STAGE"
# HCM0249 da xong (uncapped 30k) -> bo qua
SCENES="HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437"

for s in $SCENES; do
  echo "############## [CAPPED] SCENE $s ($ITERS iters) start $(date +%H:%M) ##############"
  MDIR="$OUTM/$s"
  if [ ! -f "$MDIR/point_cloud/iteration_$ITERS/point_cloud.ply" ]; then
    rm -rf "$MDIR"   # don thu muc train do dang (neu co) de bat dau sach
    python train.py -s "$P/$s/train" -m "$MDIR" -r 1 \
      --iterations "$ITERS" --save_iterations 7000 "$ITERS" --test_iterations "$ITERS" \
      --densify_grad_threshold 0.0006 --densify_until_iter 10000 \
      > "$HOME/train_${TAG}_${s}.log" 2>&1 \
      && echo "  train OK $(date +%H:%M)" || { echo "  TRAIN FAIL $s"; tail -15 "$HOME/train_${TAG}_${s}.log"; continue; }
  else
    echo "  (da co model, bo qua train)"
  fi
  python "$SC/render_test_poses.py" --model "$MDIR" \
    --poses "$P/$s/test/test_poses.csv" --out "$STAGE/$s" \
    > "$HOME/render_${TAG}_${s}.log" 2>&1 \
    && echo "  render OK: $(ls "$STAGE/$s" | wc -l) anh" || { echo "  RENDER FAIL $s"; tail -15 "$HOME/render_${TAG}_${s}.log"; }
done
echo "=== CAPPED BATCH DONE $(date +%H:%M) ==="
for s in HCM0249 $SCENES; do echo "  $s: $(ls "$STAGE/$s" 2>/dev/null | wc -l) anh"; done
