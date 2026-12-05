"""narrator 强模型臂（gpt-4o-v3）vs gpt-4o-mini-v3 的同病例配对比较。

配对单元 = (case, slice) 层面评分；两名 narrator 的 judge 缓存均来自
同一裁判配置（gpt-4o-mini）。逐维度报告：
  - pct_ge4（评分 >=4 的比例）与 mean
  - >=4 指标的 McNemar 精确检验（b/c 不一致对）
  - 配对 bootstrap（10000 次，按层面重抽样）差值 95% CI（pct_ge4 与 mean）

用法：PYTHONPATH=. .venv/bin/python tools/compare_narrator_gpt4o.py
输出：results/narrator_gpt4o.json + 终端汇总
"""

import glob
import json
import os

import numpy as np

NEW_DIR = "data/mvp_batch/gpt-4o-v3/judge"
REF_DIR = "data/mvp_batch/gpt-4o-mini-v3/judge"
OUT = "results/narrator_gpt4o.json"
DIMS = ["accuracy", "completeness", "teaching_quality"]
N_BOOT = 10000
rng = np.random.default_rng(42)


def load_scores(jdir: str) -> dict:
    """{(case, slice): {dim: score}}"""
    out = {}
    for fp in sorted(glob.glob(os.path.join(jdir, "*_judge.json"))):
        d = json.load(open(fp))
        for sl in d["slices"]:
            s = sl["judge"]["result"]
            out[(d["case"], sl["slice"])] = {k: s[k] for k in DIMS}
    return out


def summarize(vals: np.ndarray) -> dict:
    return {"mean": round(float(np.mean(vals)), 3),
            "pct_ge4": round(float(np.mean(vals >= 4)), 4)}


def mcnemar_exact(b: int, c: int) -> float:
    """双侧精确 McNemar：b,c 为不一致对数。"""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(a: np.ndarray, b: np.ndarray, stat) -> list:
    diffs = []
    n = len(a)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        diffs.append(stat(a[idx]) - stat(b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    new = load_scores(NEW_DIR)
    ref = load_scores(REF_DIR)
    keys = sorted(set(new) & set(ref))
    assert keys, "no paired slices"
    only_new = sorted(set(new) - set(ref))
    only_ref = sorted(set(ref) - set(new))
    if only_new or only_ref:
        print(f"[warn] unpaired slices: only_gpt4o={len(only_new)} "
              f"only_gpt4omini={len(only_ref)}")

    result = {"n_cases": len({k[0] for k in keys}),
              "n_slices_paired": len(keys),
              "subset_rule": ("gpt-4o-mini-v3 全部 50 例（排序后 *_B3.json），"
                              "未超过 50 例上限，无子集裁剪；配对单元=(case, slice)"),
              "judge_model": "gpt-4o-mini",
              "gpt4o_v3": {}, "gpt4omini_v3_same_subset": {},
              "paired_tests": {}}
    for d in DIMS:
        a = np.array([new[k][d] for k in keys], dtype=float)
        b = np.array([ref[k][d] for k in keys], dtype=float)
        result["gpt4o_v3"][d] = summarize(a)
        result["gpt4omini_v3_same_subset"][d] = summarize(b)
        ga, gb = (a >= 4).astype(int), (b >= 4).astype(int)
        n10 = int(np.sum((ga == 1) & (gb == 0)))  # gpt-4o >=4, mini <4
        n01 = int(np.sum((ga == 0) & (gb == 1)))
        result["paired_tests"][d] = {
            "diff_pct_ge4": round(float(ga.mean() - gb.mean()), 4),
            "pct_ge4_boot95CI": boot_ci(ga, gb, np.mean),
            "diff_mean": round(float(a.mean() - b.mean()), 3),
            "mean_boot95CI": boot_ci(a, b, np.mean),
            "mcnemar": {"n_gpt4o_ge4_mini_lt4": n10,
                        "n_gpt4o_lt4_mini_ge4": n01,
                        "p_exact": round(mcnemar_exact(n10, n01), 4)},
        }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
