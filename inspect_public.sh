#!/usr/bin/env bash
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
P=/mnt/e/DungPT/VAI_NVS_DATA/phase1/public_set
SC=/mnt/e/DungPT/var2026/scripts
for s in $(ls "$P" | grep -v DS_Store); do
  M=$(python "$SC/inspect_colmap.py" "$P/$s" 2>&1 | grep -oE 'params \[[^]]*\]')
  gt=$(ls "$P/$s/test/images" 2>/dev/null | wc -l)
  echo "$s | GT=$gt | $M"
done
