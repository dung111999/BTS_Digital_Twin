#!/usr/bin/env bash
# Xem tien do batch train. Usage: status.sh [tag]   (mac dinh q30k)
export HOME=/home/user
TAG="${1:-q30k}"
SCENES="HCM0249 HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437"
echo "===== TRANG THAI BATCH [$TAG] ====="
for s in $SCENES; do
  rnd="$HOME/submission_stage/$TAG/$s"
  nrnd=$(ls "$rnd" 2>/dev/null | wc -l)
  # xong = da render (>=1 anh) va co checkpoint cuoi (30k uncapped hoac 15k capped)
  if [ "$nrnd" -ge 1 ] && ls "$HOME/outputs_private/$TAG/$s/point_cloud/"iteration_{15000,30000}/point_cloud.ply >/dev/null 2>&1; then
    echo "  [XONG]   $s  (render $nrnd anh)"
  elif [ -f "$HOME/train_${TAG}_${s}.log" ]; then
    cur=$(tr '\r' '\n' < "$HOME/train_${TAG}_${s}.log" | grep -oE '[0-9]+/[0-9]+ ' | tail -1)
    echo "  [DANG]   $s  iter ${cur:-dang doc du lieu}"
  else
    echo "  [CHO]    $s"
  fi
done
echo "----- GPU -----"
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
