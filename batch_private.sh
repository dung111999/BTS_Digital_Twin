#!/usr/bin/env bash
# Train + render 8 scene private cho 1 submission.
# Usage: batch_private.sh <iters> <tag>
#   vd: batch_private.sh 7000 probe
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$HOME/gaussian-splatting:$PYTHONPATH"
cd "$HOME/gaussian-splatting"

ITERS="${1:-7000}"; TAG="${2:-probe}"
P=/mnt/e/DungPT/VAI_NVS_DATA/phase1/private_set1
SC=/mnt/e/DungPT/var2026/scripts
OUTM="$HOME/outputs_private/$TAG"        # model dirs
STAGE="$HOME/submission_stage/$TAG"      # renders theo cau truc <scene>/<img>.png
mkdir -p "$OUTM" "$STAGE"
SCENES="HCM0249 HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437"

for s in $SCENES; do
  echo "############## SCENE $s ($ITERS iters) ##############"
  MDIR="$OUTM/$s"
  if [ ! -f "$MDIR/point_cloud/iteration_$ITERS/point_cloud.ply" ]; then
    python train.py -s "$P/$s/train" -m "$MDIR" -r 1 \
      --iterations "$ITERS" --save_iterations "$ITERS" --test_iterations "$ITERS" \
      > "$HOME/train_${TAG}_${s}.log" 2>&1 \
      && echo "  train OK" || { echo "  TRAIN FAIL $s"; tail -15 "$HOME/train_${TAG}_${s}.log"; continue; }
  else
    echo "  (da co model, bo qua train)"
  fi
  python "$SC/render_test_poses.py" --model "$MDIR" \
    --poses "$P/$s/test/test_poses.csv" --out "$STAGE/$s" \
    > "$HOME/render_${TAG}_${s}.log" 2>&1 \
    && echo "  render OK: $(ls "$STAGE/$s" | wc -l) anh" || { echo "  RENDER FAIL $s"; tail -15 "$HOME/render_${TAG}_${s}.log"; }
done
echo "=== BATCH DONE ($TAG) ==="
echo "Scenes render duoc:"; for s in $SCENES; do echo "  $s: $(ls "$STAGE/$s" 2>/dev/null | wc -l) anh"; done
