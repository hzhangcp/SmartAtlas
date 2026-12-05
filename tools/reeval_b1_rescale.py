"""B1R 缓存的离线重评估 + [0,1000] 归一化坐标诊断性重缩放（Gemini/Qwen3 通用）。

与 tools/reeval_b1_qwen.py 相同的原始口径（掩码做 B1R 旋转 fliplr(rot90(m,1))，
就地刷新 b1_eval），另外复现 qwen3-vl 臂的 "_b1_rescale_diagnostic" 诊断：
若模型输出为 [0,1000] 归一化坐标，按 x*W/1000, y*H/1000 重缩放到像素后
再评估一次（诊断性，不改协议口径）。

输出（写入 data/mvp_batch/<out_name>/）：
  - 每个 *_B1R.json 内的 b1_eval 被就地刷新（原始口径）
  - _b1_reeval_summary.json       原始口径汇总
  - _b1_rescale_diagnostic.json   重缩放诊断汇总 + 协议口径出图比例
  - per_point_drift.csv           逐点明细（原始与重缩放两套）

用法：PYTHONPATH=. .venv/bin/python tools/reeval_b1_rescale.py [out_name]
"""

import csv
import copy
import glob
import json
import os
import sys

import numpy as np

from smartatlas.atlas_pipeline import radgenome_paths
from smartatlas.evaluate import eval_b1_slice, resolve_name, summarize_b1
from tools.reeval_b1 import load_needed_masks

BASE = "data/RadGenome/dataset"


def needed_canonicals(data: dict) -> set[str]:
    """从预测名称收集评估所需的规范结构键（走 evaluate.resolve_name，
    支持中文与英文别名）。"""
    needed = set()
    for sl in data["slices"]:
        for s in sl["llm"]["result"]["structures"]:
            needed.update(resolve_name(s["name"]))
    return needed


def rescale_structures(structures: list[dict], w: int, h: int) -> list[dict]:
    """[0,1000] 归一化坐标 -> 像素坐标的诊断性重缩放副本。"""
    out = copy.deepcopy(structures)
    for s in out:
        p = s.get("point")
        if p and len(p) == 2:
            s["point"] = [p[0] * w / 1000.0, p[1] * h / 1000.0]
    return out


def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "gemini-pro"
    model_dir = os.path.join("data/mvp_batch", out_name)
    rows_raw, rows_rescaled, csv_rows, n_files = [], [], [], 0
    n_points_total, n_out_of_image = 0, 0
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
            structures = sl["llm"]["result"]["structures"]
            h = next(iter(mask_slices.values())).shape[0] if mask_slices else None
            w = next(iter(mask_slices.values())).shape[1] if mask_slices else None
            # 原始口径
            new_rows = eval_b1_slice(structures, mask_slices)
            sl["b1_eval"] = new_rows
            rows_raw.append(new_rows)
            # 诊断性重缩放口径
            rs_rows = eval_b1_slice(rescale_structures(structures, w, h), mask_slices)
            rows_rescaled.append(rs_rows)
            # 逐点明细 + 出图统计（协议原始口径）
            for s, r, rr in zip(structures, new_rows, rs_rows):
                pt = s.get("point")
                out_img = None
                if pt is not None and h is not None:
                    out_img = not (0 <= pt[0] < w and 0 <= pt[1] < h)
                    n_points_total += 1
                    n_out_of_image += int(out_img)
                csv_rows.append({
                    "case": case, "slice": z, "anchor": sl.get("anchor", ""),
                    "name": s.get("name", ""),
                    "x": pt[0] if pt else "", "y": pt[1] if pt else "",
                    "name_matched": r.get("matched", False),
                    "out_of_image": out_img,
                    "point_in_mask": r.get("point_in_mask", ""),
                    "drift_voxels": r.get("drift_voxels") if r.get("drift_voxels") not in (None, float("inf")) else "",
                    "point_in_mask_yflip": r.get("point_in_mask_yflip", ""),
                    "drift_voxels_yflip": r.get("drift_voxels_yflip") if r.get("drift_voxels_yflip") not in (None, float("inf")) else "",
                    "point_in_mask_rescaled": rr.get("point_in_mask", ""),
                    "drift_voxels_rescaled": rr.get("drift_voxels") if rr.get("drift_voxels") not in (None, float("inf")) else "",
                })
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        n_files += 1
        if n_files % 10 == 0:
            print(f"{model_dir}: {n_files} cases done")

    summary = summarize_b1(rows_raw)
    summary["n_cases"] = n_files
    summary["model_dir"] = model_dir
    with open(os.path.join(model_dir, "_b1_reeval_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    diag = summarize_b1(rows_rescaled)
    diag["n_points_total"] = n_points_total
    diag["out_of_image_rate_protocol"] = (
        round(n_out_of_image / n_points_total, 4) if n_points_total else None)
    diag["method"] = ("diagnostic only: model outputs [0,1000] normalized coords; "
                      "rescaled to pixels via x*W/1000, y*H/1000 before eval")
    with open(os.path.join(model_dir, "_b1_rescale_diagnostic.json"), "w",
              encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=1)

    csv_path = os.path.join(model_dir, "per_point_drift.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
        if csv_rows:
            writer.writeheader()
            writer.writerows(csv_rows)
    print(f"== {model_dir} == ({n_files} cases)")
    print("raw:", json.dumps(summary, ensure_ascii=False, indent=1))
    print("rescaled:", json.dumps(diag, ensure_ascii=False, indent=1))
    print(f"per-point CSV -> {csv_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
