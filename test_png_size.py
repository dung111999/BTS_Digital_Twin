import os, io
from PIL import Image
import numpy as np
src = "/home/user/outputs/hcm0031_30k/test_render/DJI_20241227155326_0006_V.png"
im = Image.open(src).convert("RGB")
print("size", im.size, "orig bytes", os.path.getsize(src))

def sz(**kw):
    b = io.BytesIO(); im.save(b, format="PNG", **kw); return b.tell()

print("PNG optimize+lvl9:", sz(optimize=True, compress_level=9))

# giam nhe entropy: quantize 24-bit -> bo bit thap (posterize nhe) van la PNG 24-bit
for bits in (7, 6, 5):
    arr = np.asarray(im).astype(np.uint8)
    mask = np.uint8(0xFF << (8 - bits))
    q = Image.fromarray(arr & mask)
    b = io.BytesIO(); q.save(b, format="PNG", optimize=True, compress_level=9)
    print(f"posterize {bits}bit PNG:", b.tell())

# pngquant-style: palette 256 (lossy)
p = im.quantize(colors=256, method=Image.FASTOCTREE, dither=Image.FLOYDSTEINBERG)
b = io.BytesIO(); p.save(b, format="PNG", optimize=True); print("palette256 PNG:", b.tell())
