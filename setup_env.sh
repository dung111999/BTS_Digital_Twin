#!/usr/bin/env bash
# Setup môi trường 3DGS cho VAR 2026 trong WSL Ubuntu (không cần sudo).
# Chống rò biến HOME của Windows.
set -e
export HOME=/home/user
cd "$HOME"

MC="$HOME/miniconda3"
ENV_NAME=gs

echo "=== [1/4] Miniconda ==="
if [ ! -x "$MC/bin/conda" ]; then
  echo "downloading miniconda..."
  curl -fsSL -o /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  rm -rf "$MC"
  bash /tmp/miniconda.sh -b -p "$MC"
fi
source "$MC/etc/profile.d/conda.sh"
conda config --set solver classic
conda config --set auto_activate_base false
# Chi dung conda-forge (tranh ToS cua Anaconda defaults)
conda config --remove-key channels 2>/dev/null || true
conda config --add channels conda-forge
conda config --set channel_priority flexible
echo "conda: $(conda --version)"

echo "=== [2/4] Tao env $ENV_NAME (python 3.11) ==="
if ! conda env list | grep -q "/$ENV_NAME$"; then
  conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV_NAME"
python --version

echo "=== [3/4] Toolchain build (gcc/gxx/cmake/ninja) tu conda-forge ==="
conda install -y -c conda-forge --override-channels \
  gcc_linux-64=12 gxx_linux-64=12 cmake ninja
echo "gcc: $($CC --version | head -1 2>/dev/null || echo n/a)"

echo "=== [4/4] CUDA toolkit 11.8 (nvcc) tu nvidia channel ==="
conda install -y -c "nvidia/label/cuda-11.8.0" -c conda-forge --override-channels cuda-toolkit
echo "nvcc: $("$MC/envs/$ENV_NAME/bin/nvcc" --version 2>/dev/null | tail -2 | head -1 || echo n/a)"

echo "=== DONE SETUP ENV ==="
