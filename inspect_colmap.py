import sys, os
sys.path.append("/home/user/gaussian-splatting")
from scene.colmap_loader import read_intrinsics_binary, read_extrinsics_binary
scene = sys.argv[1]
cams = read_intrinsics_binary(os.path.join(scene, "train/sparse/0/cameras.bin"))
for cid, c in cams.items():
    print("camera_id", cid, "model", c.model, "w", c.width, "h", c.height, "params", list(c.params))
try:
    ext = read_extrinsics_binary(os.path.join(scene, "train/sparse/0/images.bin"))
    print("num images in sparse:", len(ext))
except Exception as e:
    print("ext read err:", e)
