"""批量 TS 后端验证：RadGenome 容积 -> 修正 z 间距 -> TS 推理 -> 与 RG 掩码算 Dice。

用法：PYTHONPATH=. .venv/bin/python tools/run_ts_batch.py <n_cases> [start_idx]
输出：data/ts_infer/<case>/  每例 TS 掩码；data/ts_infer/_dice_summary.csv

注意：RadGenome 容积的 affine 是单位阵（元数据被抹掉），实际重采样为
1x1x3mm；必须先把 z 间距改回 3mm 再喂 TS，否则分割崩溃（平均 Dice 0.37）。
"""

import csv
import json
import os
import sys
import traceback

import nibabel as nib
import numpy as np

from smartatlas.vocab import CANONICAL

BASE = "data/RadGenome/dataset"
OUT = "data/ts_infer"
TMP_FIXED = "data/ts_infer/_fixed_input"

ROI_SUBSET = [v["ts"] for v in CANONICAL.values() if v.get("ts")]


def fix_z_spacing(volume_path: str, out_path: str, z_mm: float = 3.0) -> None:
    img = nib.load(volume_path)
    aff = img.affine.copy()
    cur = float(np.linalg.norm(aff[:, 2]))
    aff[:, 2] = aff[:, 2] * (z_mm / cur)
    nib.save(nib.Nifti1Image(img.get_fdata(), aff), out_path)


def dice_report(case: str, ts_dir: str, rg_dir: str) -> dict:
    row = {"case": case}
    for canonical, names in CANONICAL.items():
        ts_name, rg_name = names.get("ts"), names.get("rg")
        if not ts_name or not rg_name:
            continue
        ts_p = os.path.join(ts_dir, f"{ts_name}.nii.gz")
        rg_p = os.path.join(rg_dir, f"{rg_name}.nii.gz")
        if not (os.path.exists(ts_p) and os.path.exists(rg_p)):
            continue
        a = nib.load(ts_p).get_fdata() > 0.5
        b = nib.load(rg_p).get_fdata() > 0.5
        if a.shape != b.shape:
            # 视频路径下 H.264 会把奇数边长裁掉 1 像素，掩码比原容积小一圈；
            # 两端补零对齐到最大形状（裁剪发生在末尾，末尾补零即还原对齐）。
            if all(abs(x - y) <= 1 for x, y in zip(a.shape, b.shape)):
                shape = tuple(max(x, y) for x, y in zip(a.shape, b.shape))
                pa = np.zeros(shape, bool); pa[tuple(slice(0, s) for s in a.shape)] = a
                pb = np.zeros(shape, bool); pb[tuple(slice(0, s) for s in b.shape)] = b
                a, b = pa, pb
            else:
                row[canonical] = ""
                continue
        row[canonical] = round(2 * (a & b).sum() / max(a.sum() + b.sum(), 1), 4)
    vals = [v for k, v in row.items() if k != "case" and v != ""]
    row["mean_dice"] = round(float(np.mean(vals)), 4) if vals else ""
    return row


def main():
    from totalsegmentator.python_api import totalsegmentator

    n_cases = int(sys.argv[1])
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    with open("data/radgenome_valid_manifest.json") as f:
        matched = json.load(f)["matched"]
    cases = matched[start:start + n_cases]

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP_FIXED, exist_ok=True)
    csv_path = os.path.join(OUT, "_dice_summary.csv")
    fieldnames = ["case"] + [k for k, v in CANONICAL.items() if v.get("ts")] + ["mean_dice"]
    existed = os.path.exists(csv_path)
    csvfile = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    if not existed:
        writer.writeheader()

    for i, case in enumerate(cases):
        ts_dir = os.path.join(OUT, case)
        rg_dir = os.path.join(BASE, "valid_anatomy_mask", f"seg_{case}")
        try:
            if not os.path.exists(os.path.join(ts_dir, "trachea.nii.gz")):
                parts = case.split("_")
                vol = os.path.join(BASE, "valid_preprocessed",
                                   f"{parts[0]}_{parts[1]}",
                                   f"{parts[0]}_{parts[1]}{parts[2]}",
                                   f"{case}.nii.gz")
                fixed = os.path.join(TMP_FIXED, f"{case}.nii.gz")
                if not os.path.exists(fixed):
                    fix_z_spacing(vol, fixed)
                totalsegmentator(fixed, ts_dir, roi_subset=ROI_SUBSET, quiet=True)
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
