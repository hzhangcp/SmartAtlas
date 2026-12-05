"""TS 视频重建容积测试：MP4 -> 重建伪容积 -> TS 推理 -> Dice vs RG 掩码。

模拟"系统只有视频输入"的最严格场景：视频帧是 8-bit 加窗灰度（肺窗），
没有 HU 值。测量分割后端在这种输入上的退化幅度。

用法：PYTHONPATH=. .venv/bin/python tools/run_ts_video_recon.py <n_cases>
输出：data/ts_video_recon/<case>/ + _dice_summary.csv
"""

import csv
import json
import os
import sys
import traceback

import cv2
import nibabel as nib
import numpy as np

from smartatlas.atlas_pipeline import radgenome_paths
from smartatlas.vocab import CANONICAL
from tools.run_ts_batch import dice_report

VIDEO_DIR = "data/videos"
OUT = "data/ts_video_recon"
ROI_SUBSET = [v["ts"] for v in CANONICAL.values() if v.get("ts")]


def video_to_volume(video_path: str, out_nii: str,
                    display_oriented: bool = False) -> None:
    """MP4 逐帧解码，堆叠为 3D 容积（8-bit 灰度，z 间距按 3mm 写入）。

    display_oriented: 帧为阅片位显示方向的真实录屏（脊柱在下、患者右在左）。
        此时帧的行/列轴与 (R,A,S) 体素轴不一致，直接堆叠会让 affine 声称的
        方向与真实解剖差一个镜像，导致 TotalSegmentator 肺叶/支气管左右判反；
        开启后重排为 (R,A,S) 体素布局（与 RadGenome 容积同约定），并在 nii
        descrip 写入标记，供渲染端决定是否旋转回阅片位。
        构造视频（帧=RadGenome 原始数组层）保持 False。
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    vol = np.stack(frames, axis=-1).astype(np.float32)
    if display_oriented:
        # 阅片位帧: 行增=图像下=患者后(-A), 列增=图像右=患者左(-R)
        # 目标 (R,A,S): axis0=+R => i=W-1-c; axis1=+A => j=H-1-r
        vol = vol[::-1, ::-1, :].transpose(1, 0, 2).copy()
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    img = nib.Nifti1Image(vol, affine)
    if display_oriented:
        img.header["descrip"] = b"display_fixed_ras"
    nib.save(img, out_nii)


def recon_is_display_fixed(recon_nii: str) -> bool:
    """重建容积是否已按 (R,A,S) 体素布局修正（渲染时需旋转回阅片位）。"""
    try:
        return b"display_fixed_ras" in bytes(nib.load(recon_nii).header["descrip"])
    except Exception:
        return False


def main():
    from totalsegmentator.python_api import totalsegmentator

    n_cases = int(sys.argv[1])
    with open("data/radgenome_valid_manifest.json") as f:
        matched = json.load(f)["matched"]
    cases = matched[:n_cases]

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "_dice_summary.csv")
    fieldnames = ["case"] + [k for k, v in CANONICAL.items() if v.get("ts")] + ["mean_dice"]
    existed = os.path.exists(csv_path)
    csvfile = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    if not existed:
        writer.writeheader()

    for i, case in enumerate(cases):
        ts_dir = os.path.join(OUT, case)
        rg_dir = os.path.join("data/RadGenome/dataset/valid_anatomy_mask", f"seg_{case}")
        try:
            if not os.path.exists(os.path.join(ts_dir, "trachea.nii.gz")):
                recon = os.path.join(OUT, f"_recon_{case}.nii.gz")
                video_to_volume(os.path.join(VIDEO_DIR, f"{case}.mp4"), recon)
                totalsegmentator(recon, ts_dir, roi_subset=ROI_SUBSET, quiet=True)
            row = dice_report(case, ts_dir, rg_dir)
            writer.writerow(row)
            csvfile.flush()
            print(f"[{i + 1}/{len(cases)}] {case} mean_dice={row['mean_dice']}")
        except Exception:
            print(f"[FAIL] {case}\n{traceback.format_exc()}")
    csvfile.close()
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
