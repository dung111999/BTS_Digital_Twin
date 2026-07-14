import torch
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
import diff_gaussian_rasterization, simple_knn, fused_ssim
print("submodules OK: diff_gaussian_rasterization, simple_knn, fused_ssim")
import numpy, lpips, skimage, plyfile, cv2
print("numpy", numpy.__version__)
print("ALL DEPS OK")
