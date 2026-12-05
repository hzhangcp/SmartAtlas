"""A：将不可解析/不可判定声称计为错误的统一 20 例保守敏感性分析。

与主分析只改分母：每病例全部原始声称为分母；3D/2D 真接触数仍为分子。
病例簇 bootstrap 10,000 次；配对两臂同步抽病例。零 API，不覆盖主结果。
"""
import json
from pathlib import Path

import numpy as np

from tools.unified_20case_compare import (
    CASE_DIR, DIR_E5, DIR_E6, DIR_TS, DIR_VID, N_BOOT, SEED,
    collect_e5, collect_e6, collect_engine_arm,
)

OUT = Path("results/a_unverifiable_sensitivity_20case.json")


def counts(case_data, dimension):
    rows = case_data["rows3d" if dimension == "3d" else "rows2d"]
    return sum(v is True for v in rows), case_data["n_claimed"]


def estimate(arm, cases, dimension):
    values = [counts(arm[c], dimension) for c in cases]
    return sum(k for k, _ in values) / sum(n for _, n in values)


def ci(arm, cases, dimension):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        sampled = rng.choice(cases, len(cases), replace=True)
        values.append(estimate(arm, sampled, dimension))
    return [round(float(np.percentile(values, q)), 4) for q in (2.5, 97.5)]


def summarize(arm, cases, dimension):
    return {"precision_all_claims_fail_if_unverifiable": round(estimate(arm, cases, dimension), 4),
            "case_cluster_ci95": ci(arm, cases, dimension)}


def paired(a, b, dimension):
    shared = sorted(set(a) & set(b))
    point = estimate(a, shared, dimension) - estimate(b, shared, dimension)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        sampled = rng.choice(shared, len(shared), replace=True)
        diffs.append(estimate(a, sampled, dimension) - estimate(b, sampled, dimension))
    return {"paired_diff_a_minus_b_pp": round(100 * point, 2),
            "diff_ci95_pp": [round(100 * float(np.percentile(diffs, q)), 2)
                             for q in (2.5, 97.5)]}


def main():
    cases = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    arms = {"volume": collect_engine_arm(DIR_TS, cases),
            "video": collect_engine_arm(DIR_VID, cases), "e5": collect_e5(cases)}
    arms["e6"], _ = collect_e6(cases)
    result = {
        "experiment": "A conservative sensitivity counting unresolved/undecidable claims as failures",
        "date": "2026-11-17", "no_api_calls": True,
        "rule": "all raw claims in denominator; true 2D/3D contacts in numerator",
        "arms": {d: {name: summarize(arm, cases, d) for name, arm in arms.items()}
                 for d in ("2d", "3d")},
        "paired": {d: {"volume_minus_e5": paired(arms["volume"], arms["e5"], d),
                       "volume_minus_e6": paired(arms["volume"], arms["e6"], d)}
                   for d in ("2d", "3d")},
        "bootstrap": {"unit": "case", "n_boot": N_BOOT, "seed": SEED},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
