#!/usr/bin/env bash
# Render test poses tu model 3DGS, va eval Score neu co GT.
# Usage: render_eval.sh <model_dir> <scene_dir> <out_dir> [psnr_max] [lpips_net]
set -e
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$HOME/gaussian-splatting:$PYTHONPATH"
cd "$HOME/gaussian-splatting"

MODEL="$1"; SCENE="$2"; OUT="$3"; PMAX="${4:-30}"; NET="${5:-alex}"
SC="/mnt/e/DungPT/var2026/scripts"

echo "=== RENDER: $MODEL -> $OUT ==="
python "$SC/render_test_poses.py" --model "$MODEL" \
  --poses "$SCENE/test/test_poses.csv" --out "$OUT"

if [ -d "$SCENE/test/images" ] && [ "$(ls -A "$SCENE/test/images" 2>/dev/null)" ]; then
  echo "=== EVAL (co GT) ==="
  python "$SC/eval_score.py" --pred "$OUT" --gt "$SCENE/test/images" \
    --psnr-max "$PMAX" --lpips-net "$NET" --csv "$OUT/../eval_$(basename "$SCENE").csv"
else
  echo "(khong co GT -> bo qua eval; day la private set)"
fi
