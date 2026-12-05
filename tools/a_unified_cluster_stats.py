"""A 终稿：统一 20 例两臂维度的病例聚类区间与配对差值。

只读既有缓存，复用 unified_20case_compare.py 的逐臂收集器，不调用 API，
不覆盖原结果。2D 中 None 为不可判定并排除；bootstrap 以病例为重采样单位，
保留该病例的全部声称。配对两臂同步抽取相同病例。
"""
import json
from pathlib import Path

import numpy as np

from tools.unified_20case_compare import (
    CASE_DIR, DIR_E5, DIR_E6, DIR_TS, DIR_VID, N_BOOT, SEED,
    collect_e5, collect_e6, collect_engine_arm,
)

OUT = Path("results/a_unified_20case_cluster_stats.json")


def rows(case_data, dimension):
    values = case_data["rows3d" if dimension == "3d" else "rows2d"]
    return np.asarray([v for v in values if v is not None], dtype=float)


def micro(arm, cases, dimension):
    arrays = [rows(arm[c], dimension) for c in cases]
    arrays = [a for a in arrays if a.size]
    if not arrays:
        return None
    values = np.concatenate(arrays)
    return float(values.mean())


def cluster_ci(arm, cases, dimension):
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(N_BOOT):
        sampled = rng.choice(cases, len(cases), replace=True)
        estimate = micro(arm, sampled, dimension)
        if estimate is not None:
            estimates.append(estimate)
    return [round(float(np.percentile(estimates, q)), 4) for q in (2.5, 97.5)]


def summarize(arm, cases, dimension):
    all_rows = [v for c in cases for v in rows(arm[c], dimension)]
    return {
        "n_cases": len(cases),
        "n_pairs": len(all_rows),
        "n_touching": int(sum(all_rows)),
        "micro_precision": round(float(np.mean(all_rows)), 4),
        "case_cluster_ci95": cluster_ci(arm, cases, dimension),
        "bootstrap": {"unit": "case", "n_boot": N_BOOT, "seed": SEED},
    }


def paired(a, b, dimension):
    shared = sorted(set(a) & set(b))
    shared = [c for c in shared if rows(a[c], dimension).size and rows(b[c], dimension).size]
    point_a, point_b = micro(a, shared, dimension), micro(b, shared, dimension)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        sampled = rng.choice(shared, len(shared), replace=True)
        diffs.append(micro(a, sampled, dimension) - micro(b, sampled, dimension))
    return {
        "n_cases": len(shared),
        "precision_a": round(point_a, 4), "precision_b": round(point_b, 4),
        "paired_micro_diff_a_minus_b_pp": round(100 * (point_a - point_b), 2),
        "diff_ci95_pp": [round(100 * float(np.percentile(diffs, q)), 2)
                         for q in (2.5, 97.5)],
        "bootstrap": {"unit": "paired cases", "n_boot": N_BOOT, "seed": SEED},
    }


def main():
    cases = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    arms = {
        "volume": collect_engine_arm(DIR_TS, cases),
        "video": collect_engine_arm(DIR_VID, cases),
        "e5": collect_e5(cases),
    }
    arms["e6"], _ = collect_e6(cases)
    result = {
        "experiment": "A unified 20-case 2D/3D case-cluster revision analysis",
        "date": "2026-11-17", "no_api_calls": True,
        "source_analysis": "results/unified_20case_compare.json",
        "arms": {
            dimension: {name: summarize(arm, cases, dimension)
                        for name, arm in arms.items()}
            for dimension in ("2d", "3d")
        },
        "paired": {
            dimension: {
                "volume_minus_video": paired(arms["volume"], arms["video"], dimension),
                "volume_minus_e5": paired(arms["volume"], arms["e5"], dimension),
                "volume_minus_e6": paired(arms["volume"], arms["e6"], dimension),
            } for dimension in ("2d", "3d")
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
