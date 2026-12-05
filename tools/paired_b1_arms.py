"""Table 1 两臂（gpt-4o-mini 300 例 / gpt-4o 198 例）病例重叠核查 + 配对检验。

结论先行：gpt-4o 的 198 例全部 ⊂ gpt-4o-mini 的 300 例（逐病例名单比较），
因此 results/stats_tests.json 中 B_drift 原有的"独立样本"处理不适用于重叠
部分；本脚本对两臂共享的逐点记录做配对分析：
  - in-mask（point_in_mask）比例：精确 McNemar（逐点配对）
  - drift_voxels：Wilcoxon 符号秩（命中点 drift 记 0，未命中点封顶 522，
    与 tools/stats_tests.py 的 DRIFT_CAP 口径一致）

匹配键：(case, slice_z, name, candidates)。两臂同一病例的选层均由同一套
银标准掩码几何决定，slice z 一致；同键重复记录（同一层面同名同候选集出现
多次）无法一一对应，剔除并计数。

用法：PYTHONPATH=. .venv/bin/python tools/paired_b1_arms.py
输出：追加 results/stats_tests.json 的 "paired_b1_arms" 键 + stdout 汇总。
"""

import glob
import json
import os
from collections import Counter

import numpy as np
from scipy import stats

DRIFT_CAP = 522.0  # 与 smartatlas/evaluate.py / tools/stats_tests.py 一致
MINI_DIR = "data/mvp_batch/gpt-4o-mini"
FO_DIR = "data/mvp_batch/gpt-4o"
STATS_PATH = "results/stats_tests.json"


def load_points(group_dir):
    """{key: (hit, drift_capped)}；key=(case, slice, name, tuple(candidates))。

    返回 (points, n_dup_keys)：同键重复的记录剔除并计数。
    """
    raw = {}
    dup = 0
    for f in sorted(glob.glob(f"{group_dir}/*_B1.json")):
        case = os.path.basename(f)[:-8]
        d = json.load(open(f))
        for s in d["slices"]:
            for r in s.get("b1_eval", []):
                if not r.get("matched"):
                    continue
                key = (case, s["slice"], r["name"], tuple(r["candidates"]))
                hit = bool(r["point_in_mask"])
                drift = 0.0 if hit else min(float(r["drift_voxels"]), DRIFT_CAP)
                if key in raw:
                    dup += 1
                    raw.pop(key)  # 无法一一对应，剔除
                    continue
                raw[key] = (hit, drift)
    return raw, dup


def case_names(group_dir):
    return {os.path.basename(f)[:-8]
            for f in glob.glob(f"{group_dir}/*_B1.json")}


def main():
    files_mini, files_4o = case_names(MINI_DIR), case_names(FO_DIR)
    pm, dup_m = load_points(MINI_DIR)
    p4, dup_4 = load_points(FO_DIR)

    cases_mini = {k[0] for k in pm}
    cases_4o = {k[0] for k in p4}
    overlap_cases = sorted(cases_mini & cases_4o)
    shared_keys = sorted(set(pm) & set(p4))

    hit_m = np.array([pm[k][0] for k in shared_keys])
    hit_4 = np.array([p4[k][0] for k in shared_keys])
    dr_m = np.array([pm[k][1] for k in shared_keys])
    dr_4 = np.array([p4[k][1] for k in shared_keys])

    b = int((hit_m & ~hit_4).sum())   # 仅 mini 命中
    c = int((~hit_m & hit_4).sum())   # 仅 4o 命中
    mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else None

    diff = dr_4 - dr_m
    wil = stats.wilcoxon(diff, zero_method="zsplit")

    out = {
        "question": "Table 1 两臂病例是否重叠；若重叠，共享逐点记录的配对检验",
        "case_overlap": {
            "n_case_files_mini": len(files_mini), "n_case_files_4o": len(files_4o),
            "n_case_files_overlap": len(files_mini & files_4o),
            "n_cases_with_matched_points_mini": len(cases_mini),
            "n_cases_with_matched_points_4o": len(cases_4o),
            "n_overlap_with_matched_points": len(overlap_cases),
            "verdict": ("gpt-4o 臂全部病例 ⊂ gpt-4o-mini 臂（完全重叠，"
                        "gpt-4o 臂是 mini 臂的子集）"
                        if files_4o <= files_mini else "部分重叠"),
            "note": "stats_tests.json 原 B_drift 按'不同病例集'独立样本处理，"
                    "对重叠部分不成立；此处补配对检验（两臂各自的全部点仍见 B_drift）"},
        "matching": {
            "key": "(case, slice_z, name, candidates)",
            "n_points_mini": len(pm), "n_points_4o": len(p4),
            "n_paired_points": len(shared_keys),
            "n_dup_keys_dropped_mini": dup_m, "n_dup_keys_dropped_4o": dup_4,
            "coverage_of_4o_points": round(len(shared_keys) / len(p4), 4),
            "coverage_note": ("两臂 B1 点由各自 LLM 自由列出结构产生，结构清单/点名"
                              "不同，仅同 (name, candidates) 键的点可配对；未配对的"
                              "点为一臂独有输出，不存在对应的另一臂观测")},
        "mcnemar_in_mask": {
            "test": "McNemar exact (paired, per-point)",
            "in_mask_rate_mini": round(float(hit_m.mean()), 4),
            "in_mask_rate_4o": round(float(hit_4.mean()), 4),
            "b_mini_hit_only": b, "c_4o_hit_only": c,
            "n_discordant": b + c, "p": float(mc) if mc is not None else None},
        "wilcoxon_drift": {
            "test": "Wilcoxon signed-rank on drift_voxels diff (4o - mini); "
                    "命中点 drift=0，未命中封顶 522 体素",
            "median_drift_mini": float(np.median(dr_m)),
            "median_drift_4o": float(np.median(dr_4)),
            "mean_diff_4o_minus_mini": round(float(diff.mean()), 3),
            "statistic": float(wil.statistic), "p": float(wil.pvalue)},
        "source": ("data/mvp_batch/gpt-4o-mini/*_B1.json 与 "
                   "data/mvp_batch/gpt-4o/*_B1.json 的 b1_eval 逐点记录"),
    }

    with open(STATS_PATH, encoding="utf-8") as f:
        res = json.load(f)
    res["paired_b1_arms"] = out
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nappended -> {STATS_PATH} [paired_b1_arms]")


if __name__ == "__main__":
    main()
