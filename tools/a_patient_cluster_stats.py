"""A：按 CT-RATE/RadGenome 患者目录重采样（而非按 volume）。

valid_1016_a_1 等文件位于 valid_1016/valid_1016a/ 下；数字目录作为患者键。
统一 20 volume 实际为17患者；50 volume 为36患者。主20例同时计算2D/3D，
50例补充3D体积-vs-E5配对。零 API，不覆盖 volume-cluster 结果。
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.unified_20case_compare import (
    CASE_DIR, DIR_E5, DIR_E6, DIR_TS, DIR_VID, N_BOOT, SEED,
    collect_e5, collect_e6, collect_engine_arm, radgenome_paths,
)
from tools.a_unified_cluster_stats import micro, rows

OUT = Path("results/a_patient_cluster_stats.json")


def patient(case):
    match = re.match(r"valid_(\d+)_", case)
    if not match:
        raise ValueError(case)
    return match.group(1)


def patient_map(cases):
    result = defaultdict(list)
    for case in cases:
        result[patient(case)].append(case)
        volume, _ = radgenome_paths("data/RadGenome/dataset", case)
        if f"/valid_{patient(case)}/" not in volume:
            raise ValueError(f"patient folder mismatch: {case} -> {volume}")
    return dict(result)


def resampled_cases(pmap, rng):
    patients = sorted(pmap)
    sampled = rng.choice(patients, len(patients), replace=True)
    return [c for p in sampled for c in pmap[p]]


def cluster_ci(arm, pmap, dimension):
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(N_BOOT):
        estimates.append(micro(arm, resampled_cases(pmap, rng), dimension))
    return [round(float(np.percentile(estimates, q)), 4) for q in (2.5, 97.5)]


def summarize(arm, pmap, dimension):
    cases = sorted({c for group in pmap.values() for c in group})
    values = [v for c in cases for v in rows(arm[c], dimension)]
    return {"n_volumes": len(cases), "n_patients": len(pmap),
            "micro_precision": round(float(np.mean(values)), 4),
            "patient_cluster_ci95": cluster_ci(arm, pmap, dimension)}


def paired(a, b, pmap, dimension):
    cases = sorted({c for group in pmap.values() for c in group})
    pa = micro(a, cases, dimension)
    pb = micro(b, cases, dimension)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        sampled = resampled_cases(pmap, rng)
        diffs.append(micro(a, sampled, dimension) - micro(b, sampled, dimension))
    return {"n_volumes": len(cases), "n_patients": len(pmap),
            "paired_diff_a_minus_b_pp": round(100 * (pa - pb), 2),
            "diff_ci95_pp": [round(100 * float(np.percentile(diffs, q)), 2)
                             for q in (2.5, 97.5)]}


def main():
    cases20 = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    arms20 = {"volume": collect_engine_arm(DIR_TS, cases20),
              "video": collect_engine_arm(DIR_VID, cases20),
              "e5": collect_e5(cases20)}
    arms20["e6"], _ = collect_e6(cases20)
    pmap20 = patient_map(cases20)
    cases50 = sorted(p.name.removesuffix("_B3.json")
                     for p in Path(DIR_TS).glob("valid_*_B3.json"))
    # 50例两臂重新收集，不使用20例子集代替
    volume50 = collect_engine_arm(DIR_TS, cases50)
    e550 = collect_e5(cases50)
    pmap50 = patient_map(cases50)
    result = {
        "experiment": "A patient-cluster bootstrap using numeric CT-RATE patient folders",
        "date": "2026-11-18", "no_api_calls": True,
        "patient_rule": "valid_<patient>_<volume>_1 and directory valid_<patient>/valid_<patient><volume>/",
        "arms20": {d: {name: summarize(arm, pmap20, d) for name, arm in arms20.items()}
                   for d in ("2d", "3d")},
        "paired20": {d: {"volume_minus_e5": paired(arms20["volume"], arms20["e5"], pmap20, d),
                         "volume_minus_e6": paired(arms20["volume"], arms20["e6"], pmap20, d)}
                     for d in ("2d", "3d")},
        "secondary50_3d": {
            "volume": summarize(volume50, pmap50, "3d"),
            "e5": summarize(e550, pmap50, "3d"),
            "volume_minus_e5": paired(volume50, e550, pmap50, "3d"),
        },
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
