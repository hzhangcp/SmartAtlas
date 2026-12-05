"""外部数据集上的计算一致性：几何引擎在 TotalSegmentator 官方数据上的迁移。

目的：检查“自动选五个教学层面代理 + 毗邻关系几何推导”这套纯几何引擎
在独立数据集（不同中心/扫描仪/命名体系）上的计算表现。全部为确定性
计算，无随机性、无模型训练——指标是覆盖率与实现一致性，不是人工解剖验证：

  - anchor_detection：每个锚点的检出率（掩码不全的病例记 missing）
  - ordering：五层面头->尾顺序是否单调（违反数）
  - adjacency_2d3d：关键层面上 2D 接触对中，3D 也接触的比例；
    同一膨胀规则下该蕴含由嵌套层面/容积在数学上保证，仅用于实现检查，
    不应作为普通二项准确率或独立解剖验证证据。

用法：PYTHONPATH=. .venv/bin/python tools/run_ts_external.py [n_cases]
输出：data/ts_external/_summary.json + per_case.csv
"""

import csv
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy import ndimage

from smartatlas.atlas_pipeline import load_case, select_key_slices
from smartatlas.slice_render import slice_touching_pairs
from smartatlas.vocab import ANCHOR_DEFINITIONS

BASE = "data/TotalSegmentator"
OUT = "data/ts_external"


def anchor_rank(anchor: str) -> int:
    return list(ANCHOR_DEFINITIONS).index(anchor.split("+")[0])


def run_one(case: str) -> dict:
    vol = os.path.join(BASE, case, "ct.nii.gz")
    seg = os.path.join(BASE, case, "segmentations")
    try:
        _, masks, affine = load_case(vol, seg, "ts", load_volume=False)
        if len(masks) < 5:
            return {"case": case, "status": "too_few_masks"}
        slices = select_key_slices(masks, affine)
        anchors = [s["anchor"] for s in slices]
        found = {x for a in anchors for x in a.split("+")}

        # 顺序一致性：头->尾排序后，锚点定义顺序应单调不减
        ranks = [anchor_rank(a) for a in anchors]
        monotonic = all(b >= a for a, b in zip(ranks, ranks[1:]))

        # 2D 层面接触 vs 3D 接触一致性
        n_2d, n_3d = 0, 0
        for s in slices:
            z = s["slice"]
            ms = {n: m[:, :, z] for n, m in masks.items()}
            for a, b in slice_touching_pairs(ms):
                n_2d += 1
                if (ndimage.binary_dilation(masks[a], iterations=1) & masks[b]).any():
                    n_3d += 1

        return {"case": case, "status": "ok", "n_masks": len(masks),
                "n_slices_selected": len(slices),
                **{f"has_{a}": int(a in found) for a in ANCHOR_DEFINITIONS},
                "ordering_monotonic": int(monotonic),
                "adj_2d_pairs": n_2d, "adj_2d3d_consistent": n_3d}
    except Exception:
        return {"case": case, "status": "error", "err": traceback.format_exc()[-300:]}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
    with open("data/coverage.csv") as f:
        rows = list(csv.DictReader(f))
    # 核心结构齐全（肺五叶+气管+心+主动脉+食管+SVC）的病例
    core = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
            "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea", "heart",
            "aorta", "esophagus", "superior_vena_cava"]
    cases = [r["case"] for r in rows
             if all(r.get(c, "0") not in ("0", "") for c in core)][:n]
    print(f"{len(cases)} cases with full core coverage")

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "per_case.csv")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            done = {r["case"] for r in csv.DictReader(f)}
    todo = [c for c in cases if c not in done]
    print(f"{len(done)} cached, {len(todo)} to run")

    keys = ["case", "status", "n_masks", "n_slices_selected",
            *[f"has_{a}" for a in ANCHOR_DEFINITIONS],
            "ordering_monotonic", "adj_2d_pairs", "adj_2d3d_consistent", "err"]
    mode = "a" if done else "w"
    csvfile = open(csv_path, mode, newline="")
    writer = csv.DictWriter(csvfile, fieldnames=keys, extrasaction="ignore")
    if not done:
        writer.writeheader()

    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(run_one, c): c for c in todo}
        for i, fut in enumerate(as_completed(futures)):
            r = fut.result()
            writer.writerow(r)
            csvfile.flush()
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"progress {i + 1}/{len(todo)}")
    csvfile.close()

    with open(csv_path) as f:
        results = list(csv.DictReader(f))
    ok = [r for r in results if r["status"] == "ok"]
    summary = {
        "n_total": len(results), "n_ok": len(ok),
        "n_error": sum(1 for r in results if r["status"] == "error"),
        "n_too_few_masks": sum(1 for r in results if r["status"] == "too_few_masks"),
        "anchor_detection": {
            a: round(float(np.mean([float(r[f"has_{a}"]) for r in ok])), 4)
            for a in ANCHOR_DEFINITIONS},
        "all_five_anchors": round(float(np.mean(
            [all(r[f"has_{a}"] == "1" for a in ANCHOR_DEFINITIONS)
             for r in ok])), 4),
        "ordering_monotonic": round(float(np.mean(
            [float(r["ordering_monotonic"]) for r in ok])), 4),
        "adj_2d_pairs": sum(int(r["adj_2d_pairs"]) for r in ok),
        "adj_2d3d_consistency": round(
            sum(int(r["adj_2d3d_consistent"]) for r in ok)
            / max(sum(int(r["adj_2d_pairs"]) for r in ok), 1), 4),
    }
    with open(os.path.join(OUT, "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
