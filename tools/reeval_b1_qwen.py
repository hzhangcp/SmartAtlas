"""Qwen B1R 缓存的离线重评估：与 tools/reeval_b1.py 相同逻辑（silver-standard
掩码重算 drift，两种 y 原点假设），差异仅在掩码需先做 B1R 旋转
（fliplr(rot90(m, 1))），与 run_mvp_batch.py B1R 臂 / run_b1_qwen.py 保持一致。

输出（写入模型目录 data/mvp_batch/<out_name>/）：
  - 每个 *_B1R.json 内的 b1_eval 被就地刷新
  - _b1_reeval_summary.json  汇总（origin_top_left / origin_bottom_left）
  - per_point_drift.csv      逐点明细（病例/层/锚点/结构名/预测坐标/是否出图/
                             两种原点假设的命中与 drift，供 CDF 绘图）

用法：PYTHONPATH=. .venv/bin/python tools/reeval_b1_qwen.py [out_name]
"""

import csv
import glob
import json
import os
import sys

import numpy as np

from smartatlas.atlas_pipeline import radgenome_paths
from smartatlas.evaluate import eval_b1_slice, summarize_b1
from tools.reeval_b1 import load_needed_masks, needed_canonicals

BASE = "data/RadGenome/dataset"


def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-72b"
    model_dir = os.path.join("data/mvp_batch", out_name)
    rows_all, csv_rows, n_files = [], [], 0
    for fp in sorted(glob.glob(os.path.join(model_dir, "*_B1R.json"))):
        case = os.path.basename(fp).replace("_B1R.json", "")
        with open(fp) as f:
            data = json.load(f)
        _, mask_dir = radgenome_paths(BASE, case)
        if not os.path.isdir(mask_dir):
            print(f"[skip] {case}: no mask dir")
            continue
        masks = load_needed_masks(mask_dir, needed_canonicals(data))
        # B1R：掩码做与渲染一致的旋转变换
        rot_masks = {n: np.fliplr(np.rot90(m, 1)) for n, m in masks.items()}
        for sl in data["slices"]:
            z = sl["slice"]
            mask_slices = {n: m[:, :, z] for n, m in rot_masks.items()}
            new_rows = eval_b1_slice(sl["llm"]["result"]["structures"], mask_slices)
            sl["b1_eval"] = new_rows
            rows_all.append(new_rows)
            h = next(iter(mask_slices.values())).shape[0] if mask_slices else None
            w = next(iter(mask_slices.values())).shape[1] if mask_slices else None
            for r in new_rows:
                pt = r.get("point")
                out_img = None
                if pt is not None and h is not None:
                    out_img = not (0 <= pt[0] < w and 0 <= pt[1] < h)
                csv_rows.append({
                    "case": case, "slice": z, "anchor": sl.get("anchor", ""),
                    "name": r["name"], "x": pt[0] if pt else "", "y": pt[1] if pt else "",
                    "name_matched": r.get("matched", False),
                    "out_of_image": out_img,
                    "point_in_mask": r.get("point_in_mask", ""),
                    "drift_voxels": r.get("drift_voxels") if r.get("drift_voxels") not in (None, float("inf")) else "",
                    "point_in_mask_yflip": r.get("point_in_mask_yflip", ""),
                    "drift_voxels_yflip": r.get("drift_voxels_yflip") if r.get("drift_voxels_yflip") not in (None, float("inf")) else "",
                })
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        n_files += 1
        if n_files % 10 == 0:
            print(f"{model_dir}: {n_files} cases done")

    summary = summarize_b1(rows_all)
    summary["n_cases"] = n_files
    summary["model_dir"] = model_dir
    with open(os.path.join(model_dir, "_b1_reeval_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    csv_path = os.path.join(model_dir, "per_point_drift.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
        if csv_rows:
            writer.writeheader()
            writer.writerows(csv_rows)
    print(f"== {model_dir} == ({n_files} cases)")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"per-point CSV -> {csv_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
