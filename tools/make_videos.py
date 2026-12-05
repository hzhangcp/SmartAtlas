"""RadGenome 容积 -> 标准滚屏 MP4（肺窗，每层一帧，原始分辨率）。

层号与帧号一一对应（frame i = slice i），保证银标准坐标可直接复用。
用法：PYTHONPATH=. .venv/bin/python tools/make_videos.py <n_cases> [out_dir]
"""

import json
import os
import sys

import cv2
import nibabel as nib
import numpy as np

from smartatlas.atlas_pipeline import radgenome_paths
from smartatlas.slice_render import WINDOWS, apply_window


def volume_to_video(ct: np.ndarray, out_path: str, window: str = "lung",
                    fps: int = 20) -> None:
    width, level = WINDOWS[window]
    n_slices = ct.shape[2]
    h, w = ct.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for z in range(n_slices):
        gray = apply_window(ct[:, :, z], width, level)
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()


def main():
    n_cases = int(sys.argv[1])
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/videos"
    os.makedirs(out_dir, exist_ok=True)

    with open("data/radgenome_valid_manifest.json") as f:
        matched = json.load(f)["matched"]

    for i, case in enumerate(matched[:n_cases]):
        out_path = os.path.join(out_dir, f"{case}.mp4")
        if os.path.exists(out_path):
            continue
        vol_path, _ = radgenome_paths("data/RadGenome/dataset", case)
        ct = nib.load(vol_path).get_fdata()
        volume_to_video(ct, out_path)
        if (i + 1) % 10 == 0:
            print(f"progress {i + 1}/{n_cases}")
    print(f"done, videos in {out_dir}")


if __name__ == "__main__":
    main()
