#!/usr/bin/env python3
"""Patch gaussian-splatting/scene/dataset_readers.py cho data VAR2026:
   1) chap nhan SIMPLE_RADIAL/RADIAL/OPENCV nhu pinhole (bo distortion nho).
   2) bo qua camera khong co file anh (sparse 388 > train/images 200).
   Idempotent.
"""
import sys
p = "/home/user/gaussian-splatting/scene/dataset_readers.py"
s = open(p).read()

MARK = "# VAR2026_PATCH"
if MARK in s:
    print("already patched"); sys.exit(0)

old_assert = '''        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"'''
new_assert = '''        elif intr.model in ("SIMPLE_RADIAL", "RADIAL"):   # VAR2026_PATCH: bo distortion nho, coi nhu pinhole
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model in ("OPENCV", "FULL_OPENCV"):     # VAR2026_PATCH
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: " + str(intr.model)'''
assert old_assert in s, "khong tim thay khoi assert goc"
s = s.replace(old_assert, new_assert)

old_path = '''        image_path = os.path.join(images_folder, extr.name)
        image_name = extr.name'''
new_path = '''        image_path = os.path.join(images_folder, extr.name)
        image_name = extr.name
        if not os.path.exists(image_path):   # VAR2026_PATCH: bo qua anh khong co trong train/images
            continue'''
assert old_path in s, "khong tim thay khoi image_path goc"
s = s.replace(old_path, new_path)

open(p, "w").write(s)
print("PATCHED OK")
