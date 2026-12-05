"""Table 2 平凡毗邻基线校准（全部从缓存 + 银标准掩码真实计算，无 LLM 调用）。

背景：论文 Table 2 报告"LLM 自由判断毗邻"（unconstrained）精度 65.7%
（50 例、7,916 声称对；仅聚合数字，无逐对缓存——见 tools/stats_tests.py A1
与 肺癌gpt项目/SmartAtlas_论文1_MVP结果汇总.md §2）。审稿人要求平凡基线
校准该数字的信息量。

人群与层面：无约束臂的 50 例与几何约束 50 例/v3/TS 臂为同一批病例
（汇总文档 §2b："病例与 v3 相同，可配对"），选层由几何引擎在银标准掩码上
确定；无约束臂逐层缓存不存在，故 (case, slice) 取自
data/mvp_batch/gpt-4o-mini-v3/*_B3.json（同批 50 例 × 5 层）。

基线定义（银标准 RadGenome 掩码，2D 层面口径——与无约束 LLM 看图判断的
输入一致）：
  - 共现对：该层银标准掩码非空的结构两两组合 C(n,2)
  - 真实接触对：slice_touching_pairs（1 体素膨胀接触，
    smartatlas/slice_render.py）
  - 平凡基线精度 = 全部共现对都声称毗邻时的精度 = 接触对/共现对
  - 随机 k 对基线：从 C(n,2) 中均匀随机抽 k 对声称毗邻，其期望精度 =
    全体接触比例（超几何分布期望 = 总体比例），与 k 无关，故数值上等于
    all-pairs 基线，不再单独模拟。

用法：PYTHONPATH=. .venv/bin/python tools/trivial_baselines.py
输出：results/trivial_baselines.json + stdout；逐例缓存在
results/trivial_baselines_cache/（中断重跑自动续算）。
"""

import glob
import json
import os

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.slice_render import slice_touching_pairs

RG_BASE = "data/RadGenome/dataset"
V3_DIR = "data/mvp_batch/gpt-4o-mini-v3"
CACHE_DIR = "results/trivial_baselines_cache"
OUT_PATH = "results/trivial_baselines.json"


def case_slices():
    """{case: [(z, anchor), ...]}，取自 v3 B3 缓存。"""
    out = {}
    for f in sorted(glob.glob(f"{V3_DIR}/*_B3.json")):
        case = os.path.basename(f)[:-8]
        d = json.load(open(f))
        out[case] = [(s["slice"], s["anchor"]) for s in d["slices"]]
    return out


def per_case_counts(case, slices):
    """逐层：共现结构数、C(n,2)、接触对数、接触比例。"""
    cache_path = os.path.join(CACHE_DIR, f"{case}.json")
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    vol_path, mask_dir = radgenome_paths(RG_BASE, case)
    _, masks, _ = load_case(vol_path, mask_dir, "rg", load_volume=False)
    rows = []
    for z, anchor in slices:
        ms = {n: m[:, :, z] for n, m in masks.items()}
        n = sum(1 for m in ms.values() if m.any())
        n_cooc = n * (n - 1) // 2
        n_touch = len(slice_touching_pairs(ms))
        rows.append({"slice": int(z), "anchor": anchor,
                     "n_present": n, "n_cooccurring_pairs": n_cooc,
                     "n_touching_pairs": n_touch,
                     "touching_fraction": (n_touch / n_cooc) if n_cooc else None})
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


def main():
    cs = case_slices()
    all_rows = []
    for i, (case, slices) in enumerate(sorted(cs.items()), 1):
        rows = per_case_counts(case, slices)
        for r in rows:
            r["case"] = case
        all_rows.extend(rows)
        print(f"[{i}/{len(cs)}] {case}: "
              f"cooc={sum(r['n_cooccurring_pairs'] for r in rows)} "
              f"touch={sum(r['n_touching_pairs'] for r in rows)}", flush=True)

    total_cooc = sum(r["n_cooccurring_pairs"] for r in all_rows)
    total_touch = sum(r["n_touching_pairs"] for r in all_rows)
    fracs = [r["touching_fraction"] for r in all_rows
             if r["touching_fraction"] is not None]
    res = {
        "n_slices": len(all_rows),
        "n_cases": len(cs),
        "total_cooccurring_pairs": total_cooc,
        "total_touching_pairs": total_touch,
        "all_pairs_precision": round(total_touch / total_cooc, 4),
        "per_slice_median_touching_fraction": round(float(np.median(fracs)), 4),
        "per_slice_mean_touching_fraction": round(float(np.mean(fracs)), 4),
        "random_k_pairs_baseline": {
            "expected_precision": round(total_touch / total_cooc, 4),
            "derivation": ("从该层 C(n,2) 个共现对中均匀随机抽 k 对声称毗邻，"
                           "命中数服从超几何分布，期望精度 = 接触对/共现对，与 k "
                           "无关；因此随机基线期望精度恒等于 all-pairs 基线，"
                           "无需蒙特卡洛模拟。")},
        "population": ("无约束臂同批 50 例 × 5 层；(case, slice) 取自 "
                       "data/mvp_batch/gpt-4o-mini-v3/*_B3.json（汇总文档 §2b 载明 "
                       "v3/TS 臂与无约束 50 例同批病例），掩码为 RadGenome 银标准，"
                       "接触定义为 2D 层面 1 体素膨胀接触（slice_touching_pairs），"
                       "与无约束 LLM 看 2D 层面图判断的口径一致。"),
        "unconstrained_reference": {
            "precision": 0.657, "n_cases": 50, "n_claimed_pairs": 7916,
            "source": ("论文 Table 2 / 肺癌gpt项目/SmartAtlas_论文1_MVP结果汇总.md §2 "
                       "'B3 无几何约束（LLM 自由判断）' 行；仅聚合数字，无逐对缓存"
                       "（tools/stats_tests.py A1 已注明全盘未见明细）。")},
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\nwritten -> {OUT_PATH}")


if __name__ == "__main__":
    main()
