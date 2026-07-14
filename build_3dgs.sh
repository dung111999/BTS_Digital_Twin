#!/usr/bin/env bash
# Cài PyTorch cu118 + clone & build 3D Gaussian Splatting (Inria) trong env gs.
set -e
export HOME=/home/user
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gs

export CUDA_HOME="$HOME/miniconda3/envs/gs"
export TORCH_CUDA_ARCH_LIST="8.9"          # RTX 4000 Ada = sm_89
REPO="$HOME/gaussian-splatting"

echo "=== [1/3] PyTorch cu118 + deps ==="
pip install --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.1.2+cu118 torchvision==0.16.2+cu118
pip install plyfile tqdm opencv-python-headless lpips scikit-image \
  numpy==1.26.4 pillow

echo "=== [2/3] Clone gaussian-splatting ==="
if [ ! -d "$REPO" ]; then
  git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git "$REPO"
fi
cd "$REPO"

echo "=== [3/3] Build CUDA submodules ==="
echo "nvcc: $(nvcc --version | tail -2 | head -1)"
echo "CC=$CC"
pip install ./submodules/diff-gaussian-rasterization
pip install ./submodules/simple-knn

echo "=== verify torch+cuda ==="
python -c "import torch; print('torch', torch.__version__, 'cuda_avail', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import diff_gaussian_rasterization; import simple_knn; print('submodules OK')"
echo "=== DONE BUILD 3DGS ==="
