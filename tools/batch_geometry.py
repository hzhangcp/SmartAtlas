"""批量运行掩码几何推导：遍历 TotalSegmentator 数据集所有病例，输出每例 JSON + 汇总。

用法：
    PYTHONPATH=. .venv/bin/python tools/batch_geometry.py <dataset_root> <out_dir> [n_workers]
"""

import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

from smartatlas.mask_geometry import process_case


def find_cases(dataset_root: str) -> list[str]:
    """定位所有含 segmentations/ 子目录的病例目录。"""
    cases = []
    for entry in sorted(os.listdir(dataset_root)):
        seg_dir = os.path.join(dataset_root, entry, "segmentations")
        if os.path.isdir(seg_dir):
            cases.append(seg_dir)
    return cases


def run_one(args):
    seg_dir, out_path = args
    if os.path.exists(out_path):
        return ("skip", None)
    try:
        result = process_case(seg_dir)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return ("ok", {
            "case": result["case"],
            "n_structures": len(result["structures_found"]),
            "carina": result["carina"],
            "n_touching_pairs": sum(1 for r in result["adjacency"] if r["touching"]),
        })
    except Exception:
        return ("fail", f"{seg_dir}\n{traceback.format_exc()}")


def main():
    dataset_root, out_dir = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    os.makedirs(out_dir, exist_ok=True)
    cases = find_cases(dataset_root)
    tasks = [(seg_dir, os.path.join(out_dir, os.path.basename(os.path.dirname(seg_dir)) + ".json"))
             for seg_dir in cases]
    print(f"found {len(tasks)} cases, workers={n_workers}")

    n_ok = n_fail = 0
    summary = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (status, payload) in enumerate(ex.map(run_one, tasks, chunksize=4)):
            if status == "ok":
                n_ok += 1
                summary.append(payload)
            elif status == "fail":
                n_fail += 1
                print(f"[FAIL] {payload}")
            if (i + 1) % 100 == 0:
                print(f"progress: {i + 1}/{len(tasks)} (ok={n_ok}, fail={n_fail})")

    with open(os.path.join(out_dir, "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"done: ok={n_ok}, fail={n_fail}; per-case JSON in {out_dir}")


if __name__ == "__main__":
    main()
