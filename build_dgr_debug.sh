#!/usr/bin/env bash
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export TORCH_CUDA_ARCH_LIST="8.9"
export PATH="$CUDA_HOME/bin:$PATH"
cd "$HOME/gaussian-splatting"
LOG="$HOME/dgr_build.log"
echo "gcc: $($CC --version | head -1)"
echo "nvcc host gcc check..."
pip install --no-build-isolation --no-cache-dir ./submodules/diff-gaussian-rasterization > "$LOG" 2>&1
echo "exit=$?"
echo "===== FIRST REAL ERRORS ====="
grep -nE "error|unsupported|not supported|fatal|No such file" "$LOG" | head -25
