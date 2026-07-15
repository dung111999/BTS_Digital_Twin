#!/usr/bin/env bash
export HOME=/home/user
TAG=q30k
for s in HCM0249 HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437; do
  base="$HOME/outputs_private/$TAG/$s/point_cloud"
  ck=""
  [ -f "$base/iteration_30000/point_cloud.ply" ] && ck="30k"
  [ -f "$base/iteration_15000/point_cloud.ply" ] && ck="${ck:+$ck+}15k"
  nrnd=$(ls "$HOME/submission_stage/$TAG/$s" 2>/dev/null | wc -l)
  if [ -n "$ck" ] && [ "$nrnd" -ge 1 ]; then st="XONG"; else st="chua"; fi
  it=""
  if [ -f "$HOME/train_${TAG}_${s}.log" ]; then
    it=$(tr '\r' '\n' < "$HOME/train_${TAG}_${s}.log" | grep -oE '[0-9]+/(15000|30000)' | tail -1)
  fi
  printf "  %-8s ckpt=%-8s render=%-3s  %-5s  %s\n" "$s" "${ck:-none}" "$nrnd" "$st" "$it"
done
echo "GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
