#!/usr/bin/env bash
set -e
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs
export CUDA_HOME="$HOME/miniconda3/envs/gs"
export TORCH_CUDA_ARCH_LIST="8.9"
export PATH="$CUDA_HOME/bin:$PATH"
cd "$HOME/gaussian-splatting"

# CUDA 11.8 nvcc chi ho tro toi da gcc 11 -> ha gcc/gxx ve 11.
echo "=== ensure gcc 11 (nvcc 11.8 khong nhan gcc 12) ==="
if ! "$CC" --version 2>/dev/null | head -1 | grep -q " 11\."; then
  conda install -y -c conda-forge --override-channels gcc_linux-64=11 gxx_linux-64=11 > "$HOME/gcc11.log" 2>&1 \
    && echo "gcc11 installed" || { tail -8 "$HOME/gcc11.log"; exit 1; }
  # nap lai bien moi truong compiler sau khi doi package
  conda deactivate; conda activate gs
fi
export CC=$(ls "$CUDA_HOME"/bin/x86_64-conda-linux-gnu-cc 2>/dev/null || echo cc)
export CXX=$(ls "$CUDA_HOME"/bin/x86_64-conda-linux-gnu-c++ 2>/dev/null || echo c++)
echo "nvcc: $(which nvcc) $(nvcc --version | tail -1)"
echo "CC=$CC -> $($CC --version | head -1)"

# PyTorch 2.1.2 cpp_extension can pkg_resources -> setuptools moi (>=81) da bo.
echo "=== pin setuptools (restore pkg_resources) ==="
pip install "setuptools==69.5.1" "wheel<0.46" > "$HOME/pin_setuptools.log" 2>&1 && echo "setuptools pinned" || { tail -5 "$HOME/pin_setuptools.log"; exit 1; }
python -c "import pkg_resources; print('pkg_resources OK')"

for m in diff-gaussian-rasterization simple-knn fused-ssim; do
  echo "================ building $m ================"
  if pip install --no-build-isolation "./submodules/$m" > "$HOME/build_$m.log" 2>&1; then
    echo "OK: $m"
  else
    echo "FAIL: $m  (tail log)"; tail -30 "$HOME/build_$m.log"
    exit 1
  fi
done
echo "=== verify imports ==="
python -c "import diff_gaussian_rasterization, simple_knn, fused_ssim; print('ALL SUBMODULES IMPORT OK')"
echo "=== DONE ==="
