"""离线重评估：读取已缓存的 B1 结果 JSON，用最新别名表/掩码重算指标，不调 API。

优化：只加载预测中实际引用到的结构掩码（含脊柱并集），比全量 load_case 快得多。
用法：PYTHONPATH=. .venv/bin/python tools/reeval_b1.py
"""

import glob
import json
import os

import nibabel as nib
import numpy as np

from smartatlas.atlas_pipeline import radgenome_paths
from smartatlas.evaluate import CN_ALIAS, eval_b1_slice, summarize_b1
from smartatlas.vocab import CANONICAL

BASE = "data/RadGenome/dataset"


def needed_canonicals(data: dict) -> set[str]:
    """从预测名称收集评估所需的规范结构键。"""
    needed = set()
    for sl in data["slices"]:
        for s in sl["llm"]["result"]["structures"]:
            name = s["name"].strip()
            keys = CN_ALIAS.get(name)
            if keys is None:
                matches = [k for a, k in CN_ALIAS.items() if a in name]
                keys = sorted(matches, key=lambda k: -len(k[0]))[0] if matches else []
            needed.update(keys)
    return needed


def load_needed_masks(mask_dir: str, needed: set[str]) -> dict[str, np.ndarray]:
    masks = {}
    for canonical in needed:
        if canonical == "vertebrae":
            union = None
            for f in os.listdir(mask_dir):
                if "vertebrae" in f.lower() and f.endswith(".nii.gz"):
                    m = nib.load(os.path.join(mask_dir, f)).get_fdata() > 0.5
                    union = m if union is None else (union | m)
            if union is not None and union.any():
                masks["vertebrae"] = union
            continue
        rg = CANONICAL[canonical].get("rg")
        if not rg:
            continue
        path = os.path.join(mask_dir, f"{rg}.nii.gz")
        if os.path.exists(path):
            m = nib.load(path).get_fdata() > 0.5
            if m.any():
                masks[canonical] = m
    return masks


def main():
    for model_dir in sorted(glob.glob("data/mvp_batch/*/")):
        rows_all, n_files = [], 0
        for fp in sorted(glob.glob(os.path.join(model_dir, "*_B1.json"))):
            case = os.path.basename(fp).replace("_B1.json", "")
            with open(fp) as f:
                data = json.load(f)
            _, mask_dir = radgenome_paths(BASE, case)
            if not os.path.isdir(mask_dir):
                print(f"[skip] {case}: no mask dir")
                continue
            masks = load_needed_masks(mask_dir, needed_canonicals(data))
            for sl in data["slices"]:
                z = sl["slice"]
                mask_slices = {n: m[:, :, z] for n, m in masks.items()}
                new_rows = eval_b1_slice(sl["llm"]["result"]["structures"], mask_slices)
                sl["b1_eval"] = new_rows
                rows_all.append(new_rows)
            with open(fp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            n_files += 1
            if n_files % 10 == 0:
                print(f"{model_dir}: {n_files} cases done")
        if not n_files:
            continue
        summary = summarize_b1(rows_all)
        summary["n_cases"] = n_files
        print(f"== {model_dir} == ({n_files} cases)")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        with open(os.path.join(model_dir, "_b1_reeval_summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
