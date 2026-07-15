#!/usr/bin/env bash
# Cho HCM0249 (uncapped 30k) xong -> kill batch uncapped -> chay capped cho 7 scene con lai.
export HOME=/home/user
PLY="$HOME/outputs_private/q30k/HCM0249/point_cloud/iteration_30000/point_cloud.ply"
RND="$HOME/submission_stage/q30k/HCM0249"

echo "[orch] cho HCM0249 xong (ply + 60 anh render)... $(date +%H:%M)"
while true; do
  if [ -f "$PLY" ] && [ "$(ls "$RND" 2>/dev/null | wc -l)" -ge 60 ]; then
    break
  fi
  sleep 60
done
echo "[orch] HCM0249 XONG $(date +%H:%M). Dung batch uncapped..."
pkill -f "batch_private.sh 30000"
pkill -f "train.py"
sleep 8
echo "[orch] Khoi dong CAPPED batch cho 7 scene con lai..."
bash "$HOME/batch_private_capped.sh"
echo "[orch] HET."
