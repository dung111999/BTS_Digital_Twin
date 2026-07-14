#!/usr/bin/env bash
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
P=/mnt/e/DungPT/VAI_NVS_DATA/phase1/private_set1
SC=/mnt/e/DungPT/var2026/scripts
for s in HCM0249 HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437; do
  M=$(python "$SC/inspect_colmap.py" "$P/$s" 2>&1 | tr '\n' ' ')
  echo "$s | $M"
done
