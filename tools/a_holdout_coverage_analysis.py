"""论文 A：独立测试集的后端可覆盖性与完整配对差值分析。

仅读取冻结的 50 患者缓存，不调用 API、不修改原始结果。直接 TS 可覆盖集合
严格定义为 ROI_SUBSET 中有独立输出掩码的 22 类；几何派生左右主支气管在
TS 输入中没有 bronchi 掩码，因而不计入该后端可直接覆盖的集合。
"""
import json
from pathlib import Path

import numpy as np

from smartatlas.vocab import CANONICAL
from tools.a_independent_holdout import (
    MANIFEST, N_BOOT, ROOT, SEED, counts, metrics, prediction_levels,
    reference_levels,
)

OUT = ROOT / "coverage_analysis.json"
ARMS = ("volume", "e5", "template")
METRICS = ("relation_precision", "relation_recall", "relation_f1")


def restrict_reference(levels, allowed):
    return {
        anchor: {
            "structures": set(level["structures"]) & allowed,
            "pairs": {p for p in level["pairs"] if set(p) <= allowed},
        }
        for anchor, level in levels.items()
    }


def restrict_prediction(levels, allowed):
    """仅保留落在目标范围内的原始声称；一个原始声称仍只计一次。"""
    result = {}
    for anchor, level in levels.items():
        pairs = {}
        for raw, candidates in level["pairs"].items():
            pairs[raw] = {p for p in candidates if set(p) <= allowed}
        result[anchor] = {
            "structures": set(level["structures"]) & allowed,
            "pairs": pairs,
        }
    return result


def one_level(levels, anchor):
    return {anchor: levels[anchor]} if anchor in levels else {}


def bootstrap_ci(per_case, cases, key):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        value = metrics([per_case[c] for c in sampled])[key]
        if value is not None:
            values.append(value)
    return [float(np.percentile(values, q)) for q in (2.5, 97.5)]


def paired_differences(a, b, cases):
    rng = np.random.default_rng(SEED)
    boot = {key: [] for key in METRICS}
    for _ in range(N_BOOT):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        ma = metrics([a[c] for c in sampled])
        mb = metrics([b[c] for c in sampled])
        for key in METRICS:
            boot[key].append(ma[key] - mb[key])
    ma = metrics(list(a.values()))
    mb = metrics(list(b.values()))
    return {
        key + "_diff_pp": 100 * (ma[key] - mb[key])
        for key in METRICS
    } | {
        key + "_diff_ci95_pp": [100 * float(np.percentile(boot[key], q))
                                for q in (2.5, 97.5)]
        for key in METRICS
    }


def main():
    manifest = json.loads(MANIFEST.read_text())
    cases = manifest["cases"]
    assert len(cases) == len(set(cases)) == 50
    direct_ts = {name for name, item in CANONICAL.items() if item.get("ts")}
    assert len(CANONICAL) == 33 and len(direct_ts) == 22
    refs = {case: reference_levels(case) for case in cases}
    preds = {
        arm: {case: prediction_levels(case, arm) for case in cases}
        for arm in ARMS
    }

    scopes = {"all_33": None, "direct_ts_22": direct_ts}
    per_case = {scope: {} for scope in scopes}
    for scope, allowed in scopes.items():
        for arm in ARMS:
            per_case[scope][arm] = {}
            for case in cases:
                ref = refs[case] if allowed is None else restrict_reference(refs[case], allowed)
                pred = (preds[arm][case] if allowed is None else
                        restrict_prediction(preds[arm][case], allowed))
                per_case[scope][arm][case] = counts(ref, pred)

    result = {
        "experiment": "Independent-holdout backend coverage and paired P/R/F1 analysis",
        "no_api_calls": True,
        "n_patients": 50,
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "definitions": {
            "all_33": "31 teaching structures plus two geometrically derived main-bronchus classes",
            "direct_ts_22": "Canonical classes with a direct mask in the prespecified TS ROI subset",
            "derived_bronchi_note": "Left/right main bronchi require a bronchi input mask, absent from TS inference; they are not direct-TS-coverable.",
            "subset_scoring": "Reference targets and resolvable prediction candidates are both restricted to the scope; each raw claim counts at most once.",
        },
        "direct_ts_coverable": sorted(direct_ts),
        "not_direct_ts_coverable": sorted(set(CANONICAL) - direct_ts),
        "coverage_ceiling": {},
        "scopes": {},
        "per_level_all_33": {},
    }

    all_counts = per_case["all_33"]["volume"]
    ts_counts = per_case["direct_ts_22"]["volume"]
    for key in ("target_structures", "target_pairs"):
        full = sum(row[key] for row in all_counts.values())
        covered = sum(row[key] for row in ts_counts.values())
        result["coverage_ceiling"][key] = {
            "all_33": full,
            "direct_ts_22": covered,
            "backend_coverage_ceiling_fraction": covered / full,
            "outside_direct_ts_backend": full - covered,
        }

    for scope in scopes:
        result["scopes"][scope] = {"arms": {}, "paired_volume_minus": {}}
        for arm in ARMS:
            point = metrics(list(per_case[scope][arm].values()))
            result["scopes"][scope]["arms"][arm] = {
                "micro": point,
                "micro_ci95": {
                    key: bootstrap_ci(per_case[scope][arm], cases, key)
                    for key in ("structure_recall", *METRICS)
                },
            }
        for other in ("e5", "template"):
            result["scopes"][scope]["paired_volume_minus"][other] = paired_differences(
                per_case[scope]["volume"], per_case[scope][other], cases)

    anchors = list(next(iter(refs.values())).keys())
    for anchor in anchors:
        result["per_level_all_33"][anchor] = {}
        for arm in ARMS:
            rows = [counts(one_level(refs[case], anchor),
                           one_level(preds[arm][case], anchor)) for case in cases]
            result["per_level_all_33"][anchor][arm] = metrics(rows)

    # 新分析不得改变冻结主结果。
    frozen = json.loads((ROOT / "results.json").read_text())
    for arm in ARMS:
        for key in ("structure_recall", *METRICS):
            assert np.isclose(result["scopes"]["all_33"]["arms"][arm]["micro"][key],
                              frozen["arms"][arm]["micro"][key])
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "coverage_ceiling": result["coverage_ceiling"],
        "paired_template_all_33": result["scopes"]["all_33"]["paired_volume_minus"]["template"],
        "direct_ts_22": {
            arm: result["scopes"]["direct_ts_22"]["arms"][arm]["micro"]
            for arm in ARMS
        },
        "per_level_volume_f1": {
            anchor: values["volume"]["relation_f1"]
            for anchor, values in result["per_level_all_33"].items()
        },
    }, ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
