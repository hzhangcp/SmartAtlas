"""论文 A：独立测试集的胸骨定义敏感性与选层误差分解。

仅使用冻结缓存。胸骨排除与直接 TS 子集均离线重算；选层分析直接比较
TS 体积通路与银标准参考在同一 anchor 下的 z 索引，并在索引完全一致和
不一致的层面分别评价固定参考关系指标。不调用 API。
"""
import json
from pathlib import Path

import numpy as np

from smartatlas.vocab import CANONICAL
from tools.a_holdout_coverage_analysis import (
    ARMS, METRICS, bootstrap_ci, restrict_prediction, restrict_reference,
)
from tools.a_independent_holdout import (
    MANIFEST, ROOT, counts, metrics, prediction_levels, reference_levels,
)

OUT = ROOT / "label_slice_analysis.json"


def selected_levels(levels, anchors):
    return {a: level for a, level in levels.items() if a in anchors}


def main():
    cases = json.loads(MANIFEST.read_text())["cases"]
    refs = {case: reference_levels(case) for case in cases}
    preds = {arm: {case: prediction_levels(case, arm) for case in cases}
             for arm in ARMS}
    direct_ts = {name for name, item in CANONICAL.items() if item.get("ts")}
    scopes = {
        "no_sternum_32": set(CANONICAL) - {"sternum"},
        "direct_ts_no_sternum_21": direct_ts - {"sternum"},
    }
    result = {
        "experiment": "Independent-holdout sternum and slice-selection sensitivity",
        "no_api_calls": True,
        "n_patients": 50,
        "sternum_scopes": {},
        "slice_selection": {},
    }
    for scope, allowed in scopes.items():
        per_case = {arm: {} for arm in ARMS}
        for arm in ARMS:
            for case in cases:
                ref = restrict_reference(refs[case], allowed)
                pred = restrict_prediction(preds[arm][case], allowed)
                per_case[arm][case] = counts(ref, pred)
        result["sternum_scopes"][scope] = {"arms": {}}
        for arm in ARMS:
            point = metrics(list(per_case[arm].values()))
            result["sternum_scopes"][scope]["arms"][arm] = {
                "micro": point,
                "micro_ci95": {
                    key: bootstrap_ci(per_case[arm], cases, key)
                    for key in ("structure_recall", *METRICS)
                },
            }

    deltas = []
    by_anchor = {}
    exact_anchors = {}
    mismatch_anchors = {}
    level_accounting = {"n_reference_levels": 0, "n_volume_levels": 0,
                        "n_reference_only_anchors": 0,
                        "target_pairs_reference_only": 0}
    for case in cases:
        ref_json = json.loads((ROOT / "reference" / f"{case}.json").read_text())
        vol_json = json.loads((ROOT / "volume" / f"{case}.json").read_text())
        ref_z = {row["anchor"]: int(row["slice"]) for row in ref_json["slices"]}
        vol_z = {row["anchor"]: int(row["slice"]) for row in vol_json["slices"]}
        level_accounting["n_reference_levels"] += len(ref_z)
        level_accounting["n_volume_levels"] += len(vol_z)
        reference_only = set(ref_z) - set(vol_z)
        level_accounting["n_reference_only_anchors"] += len(reference_only)
        level_accounting["target_pairs_reference_only"] += sum(
            len(refs[case][anchor]["pairs"]) for anchor in reference_only)
        exact_anchors[case] = set()
        mismatch_anchors[case] = set()
        for anchor in sorted(set(ref_z) & set(vol_z)):
            signed = vol_z[anchor] - ref_z[anchor]
            row = {"case": case, "anchor": anchor, "reference_z": ref_z[anchor],
                   "volume_z": vol_z[anchor], "signed_difference": signed,
                   "absolute_difference": abs(signed)}
            deltas.append(row)
            by_anchor.setdefault(anchor, []).append(row)
            (exact_anchors[case] if signed == 0 else mismatch_anchors[case]).add(anchor)
    result["slice_selection"]["level_accounting"] = level_accounting

    def delta_stats(rows):
        values = np.array([r["absolute_difference"] for r in rows], dtype=float)
        signed = np.array([r["signed_difference"] for r in rows], dtype=float)
        return {
            "n": len(rows),
            "exact": int((values == 0).sum()),
            "within_2_slices": int((values <= 2).sum()),
            "exact_percent": float(100 * np.mean(values == 0)),
            "within_2_slices_percent": float(100 * np.mean(values <= 2)),
            "median_absolute_difference": float(np.median(values)),
            "p90_absolute_difference": float(np.percentile(values, 90)),
            "median_signed_difference": float(np.median(signed)),
        }

    result["slice_selection"]["overall"] = delta_stats(deltas)
    result["slice_selection"]["by_anchor"] = {
        anchor: delta_stats(rows) for anchor, rows in sorted(by_anchor.items())
    }
    result["slice_selection"]["rows"] = deltas
    for label, selected in (("exact_z", exact_anchors),
                            ("mismatched_z", mismatch_anchors)):
        result["slice_selection"][label] = {}
        for arm in ARMS:
            rows = []
            for case in cases:
                rows.append(counts(selected_levels(refs[case], selected[case]),
                                   selected_levels(preds[arm][case], selected[case])))
            result["slice_selection"][label][arm] = metrics(rows)

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "no_sternum_32_volume": result["sternum_scopes"]["no_sternum_32"]["arms"]["volume"],
        "direct_ts_no_sternum_21_volume": result["sternum_scopes"]["direct_ts_no_sternum_21"]["arms"]["volume"],
        "slice_overall": result["slice_selection"]["overall"],
        "slice_exact_z": result["slice_selection"]["exact_z"],
        "slice_mismatched_z": result["slice_selection"]["mismatched_z"],
    }, ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
