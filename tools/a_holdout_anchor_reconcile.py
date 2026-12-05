"""Reconcile merged teaching-level anchors in the frozen 50-patient holdout.

The original evaluator treated a merged key such as ``ap_window+carina`` as a
sixth, distinct anchor. This post-freeze read-only reevaluation expands every
merged row to its component proxy labels, sharing the same z and model output.
The evaluation unit is therefore patient x proxy (50 x 5 = 250 positions).

Resolved-claim precision uses positions with a reference target. Predictions on
TS-only positions are undecidable against the absent reference level: they are
excluded from resolved precision but counted as failures in all-claim precision.
No model output or frozen result file is overwritten.

Usage: PYTHONPATH=. .venv/bin/python tools/a_holdout_anchor_reconcile.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from smartatlas.vocab import ANCHOR_DEFINITIONS, CANONICAL
from tools.a_holdout_coverage_analysis import (
    bootstrap_ci, one_level, paired_differences, restrict_prediction,
    restrict_reference,
)
from tools.a_independent_holdout import (
    MANIFEST, ROOT, SEED, counts, macro_metrics, metrics, prediction_levels,
    reference_levels,
)

# Keep imports explicit; selected_levels is defined locally to avoid changing
# any frozen analysis module.
ANCHORS = tuple(ANCHOR_DEFINITIONS)
PRIMARY_ARMS = ("volume", "e5", "template")
ALL_ARMS = ("volume", "e5", "template", "e5_strict_lung", "e5_strict_dual")
METRICS = ("relation_precision", "relation_recall", "relation_f1")
OUT = ROOT / "anchor_reconciled_results.json"
MANIFEST_OUT = ROOT / "anchor_reconciled_manifest.csv"


def expand_levels(levels: dict) -> dict:
    result = {}
    for merged, level in levels.items():
        for anchor in merged.split("+"):
            if anchor not in ANCHORS:
                raise ValueError(f"Unknown anchor component: {anchor}")
            if anchor in result:
                raise ValueError(f"Duplicate expanded anchor: {anchor}")
            result[anchor] = level
    return result


def expanded_z(case: str, arm: str) -> tuple[dict, dict]:
    data = json.loads((ROOT / arm / f"{case}.json").read_text())
    z, source = {}, {}
    for row in data["slices"]:
        for anchor in row["anchor"].split("+"):
            if anchor in z:
                raise ValueError(f"Duplicate {case}/{arm}/{anchor}")
            z[anchor] = int(row["slice"])
            source[anchor] = row["anchor"]
    return z, source


def selected(levels: dict, anchors: set[str]) -> dict:
    return {a: levels[a] for a in anchors if a in levels}


def counts_with_unmatched(ref: dict, pred: dict) -> dict:
    result = counts(ref, pred)
    result.update({"unmatched_anchor_raw_claims": 0,
                   "unmatched_anchor_resolved_claims": 0,
                   "unmatched_anchor_unresolved_claims": 0})
    for anchor in set(pred) - set(ref):
        for candidates in pred[anchor]["pairs"].values():
            result["unmatched_anchor_raw_claims"] += 1
            if candidates:
                result["unmatched_anchor_resolved_claims"] += 1
            else:
                result["unmatched_anchor_unresolved_claims"] += 1
    return result


def all_claim_precision(rows: list[dict]) -> float:
    denominator = sum(r["predicted_pairs"] + r["unresolved_claims"]
                      + r["unmatched_anchor_raw_claims"] for r in rows)
    return sum(r["true_positive_claims"] for r in rows) / denominator if denominator else 0.0


def all_claim_summary(rows: list[dict]) -> dict:
    total = {key: sum(r[key] for r in rows) for key in rows[0]}
    raw = (total["predicted_pairs"] + total["unresolved_claims"]
           + total["unmatched_anchor_raw_claims"])
    return {
        "raw_claims": raw,
        "resolved_claims_at_reference_anchors": total["predicted_pairs"],
        "unresolved_claims_at_reference_anchors": total["unresolved_claims"],
        "undecidable_resolved_claims_at_ts_only_anchors": total["unmatched_anchor_resolved_claims"],
        "unresolved_claims_at_ts_only_anchors": total["unmatched_anchor_unresolved_claims"],
        "true_positive_claims": total["true_positive_claims"],
        "false_positive_resolved_claims": total["predicted_pairs"] - total["true_positive_claims"],
        "reference_target_pairs": total["target_pairs"],
        "covered_target_pairs": total["covered_target_pairs"],
        "all_claim_precision": all_claim_precision(rows),
    }


def all_claim_bootstrap(per_case: dict, cases: list[str]) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(10_000):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        values.append(all_claim_precision([per_case[c] for c in sampled]))
    return [float(np.percentile(values, q)) for q in (2.5, 97.5)]


def all_claim_paired(a: dict, b: dict, cases: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(10_000):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        values.append(all_claim_precision([a[c] for c in sampled])
                      - all_claim_precision([b[c] for c in sampled]))
    point = all_claim_precision(list(a.values())) - all_claim_precision(list(b.values()))
    return {"difference_pp": 100 * point,
            "ci95_pp": [100 * float(np.percentile(values, q)) for q in (2.5, 97.5)]}


def evaluate_scope(refs: dict, preds: dict, cases: list[str], allowed: set[str] | None,
                   arms: tuple[str, ...]) -> tuple[dict, dict]:
    per_case = {arm: {} for arm in arms}
    for arm in arms:
        for case in cases:
            ref = refs[case] if allowed is None else restrict_reference(refs[case], allowed)
            pred = (preds[arm][case] if allowed is None else
                    restrict_prediction(preds[arm][case], allowed))
            per_case[arm][case] = counts_with_unmatched(ref, pred)
    result = {"arms": {}, "paired_volume_minus": {}}
    for arm in arms:
        rows = list(per_case[arm].values())
        result["arms"][arm] = {
            "micro": metrics(rows),
            "micro_ci95": {key: bootstrap_ci(per_case[arm], cases, key)
                           for key in ("structure_recall", *METRICS)},
            "patient_macro": macro_metrics(rows),
            "all_claim": all_claim_summary(rows),
            "all_claim_ci95": all_claim_bootstrap(per_case[arm], cases),
        }
    if "volume" in arms:
        for other in ("e5", "template"):
            if other in arms:
                result["paired_volume_minus"][other] = paired_differences(
                    per_case["volume"], per_case[other], cases)
                result["paired_volume_minus"][other]["all_claim_precision"] = \
                    all_claim_paired(per_case["volume"], per_case[other], cases)
    return result, per_case


def top_volume_false_pairs(refs: dict, preds: dict, cases: list[str]) -> list[dict]:
    failures = Counter()
    multi_candidate = 0
    for case in cases:
        for anchor, target in refs[case].items():
            estimate = preds["volume"][case].get(anchor, {"pairs": {}})
            for candidates in estimate["pairs"].values():
                if not candidates or candidates & target["pairs"]:
                    continue
                if len(candidates) == 1:
                    failures[next(iter(candidates))] += 1
                else:
                    multi_candidate += 1
    rows = [{"structure_a": a, "structure_b": b, "false_claims": n}
            for (a, b), n in failures.most_common(20)]
    return {"top_single_candidate_pairs": rows,
            "multi_candidate_false_claims_not_attributed": multi_candidate}


def main() -> None:
    cases = json.loads(MANIFEST.read_text())["cases"]
    assert len(cases) == 50 and len(ANCHORS) == 5
    raw_refs = {case: reference_levels(case) for case in cases}
    raw_preds = {arm: {case: prediction_levels(case, arm) for case in cases}
                 for arm in ALL_ARMS}
    refs = {case: expand_levels(raw_refs[case]) for case in cases}
    preds = {arm: {case: expand_levels(raw_preds[arm][case]) for case in cases}
             for arm in ALL_ARMS}
    ref_z, ref_source, vol_z, vol_source = {}, {}, {}, {}
    raw_level_counts = {"reference": 0, "volume": 0}
    expanded_level_counts = {"reference": 0, "volume": 0}
    merged_rows = {"reference": [], "volume": []}
    for case in cases:
        ref_z[case], ref_source[case] = expanded_z(case, "reference")
        vol_z[case], vol_source[case] = expanded_z(case, "volume")
        for arm, z in (("reference", ref_z[case]), ("volume", vol_z[case])):
            data = json.loads((ROOT / arm / f"{case}.json").read_text())
            raw_level_counts[arm] += len(data["slices"])
            expanded_level_counts[arm] += len(z)
            for row in data["slices"]:
                if "+" in row["anchor"]:
                    merged_rows[arm].append({"case": case, "anchor": row["anchor"],
                                             "slice": int(row["slice"])})

    direct_ts = {name for name, item in CANONICAL.items() if item.get("ts")}
    scopes = {"all_33": None, "direct_ts_22": direct_ts,
              "no_sternum_32": set(CANONICAL) - {"sternum"},
              "direct_ts_no_sternum_21": direct_ts - {"sternum"}}
    result = {
        "experiment": "Post-freeze merged-anchor reconciliation of the independent holdout",
        "no_api_calls": True,
        "raw_outputs_modified": False,
        "evaluation_unit": "patient x component proxy; merged rows expanded to each component",
        "n_patients": 50,
        "n_proxy_positions": 250,
        "raw_level_counts": raw_level_counts,
        "expanded_level_counts": expanded_level_counts,
        "merged_rows": merged_rows,
        "scopes": {},
        "slice_selection": {},
        "row_manifest": str(MANIFEST_OUT),
    }
    per_case_scopes = {}
    for scope, allowed in scopes.items():
        print(f"evaluating {scope}", flush=True)
        scope_result, per_case = evaluate_scope(refs, preds, cases, allowed, PRIMARY_ARMS)
        result["scopes"][scope] = scope_result
        per_case_scopes[scope] = per_case
    primary = per_case_scopes["all_33"]

    # Per-level counts use exactly the same expanded references and predictions.
    result["per_level_all_33"] = {}
    for anchor in ANCHORS:
        result["per_level_all_33"][anchor] = {}
        for arm in PRIMARY_ARMS:
            rows = [counts_with_unmatched(one_level(refs[case], anchor),
                                          one_level(preds[arm][case], anchor))
                    for case in cases]
            result["per_level_all_33"][anchor][arm] = metrics(rows)
    assert sum(result["per_level_all_33"][a]["volume"]["target_pairs"] for a in ANCHORS) == \
        result["scopes"]["all_33"]["arms"]["volume"]["micro"]["target_pairs"]

    # E5 prompt/window sensitivity under the identical reconciled evaluator.
    strict_arms = ("e5", "e5_strict_lung", "e5_strict_dual")
    strict_result, strict_per_case = evaluate_scope(refs, preds, cases, None, strict_arms)
    result["e5_window_sensitivity"] = strict_result
    result["e5_window_sensitivity"]["paired"] = {}
    for arm in ("e5_strict_lung", "e5_strict_dual"):
        result["e5_window_sensitivity"]["paired"][f"{arm}_minus_original_e5"] = \
            paired_differences(strict_per_case[arm], strict_per_case["e5"], cases)
    result["e5_window_sensitivity"]["paired"]["strict_dual_minus_strict_lung"] = \
        paired_differences(strict_per_case["e5_strict_dual"],
                           strict_per_case["e5_strict_lung"], cases)

    # Slice agreement and exact/mismatched strata after expansion.
    deltas, exact, mismatched = [], {}, {}
    reference_only_targets = 0
    manifest_rows = []
    for case in cases:
        exact[case], mismatched[case] = set(), set()
        for anchor in ANCHORS:
            rz, vz = ref_z[case].get(anchor), vol_z[case].get(anchor)
            status = ("shared" if rz is not None and vz is not None else
                      "reference_only" if rz is not None else
                      "volume_only" if vz is not None else "missing_both")
            if status == "reference_only":
                reference_only_targets += len(refs[case][anchor]["pairs"])
            if status == "shared":
                signed = vz - rz
                row = {"case": case, "anchor": anchor, "reference_z": rz,
                       "volume_z": vz, "signed_difference": signed,
                       "absolute_difference": abs(signed)}
                deltas.append(row)
                (exact[case] if signed == 0 else mismatched[case]).add(anchor)
            manifest_row = {
                "case": case, "anchor": anchor,
                "reference_source_anchor": ref_source[case].get(anchor, ""),
                "volume_source_anchor": vol_source[case].get(anchor, ""),
                "reference_z": "" if rz is None else rz,
                "volume_z": "" if vz is None else vz,
                "status": status,
                "reference_target_pairs": len(refs[case].get(anchor, {}).get("pairs", [])),
            }
            for arm in ALL_ARMS:
                level = preds[arm][case].get(anchor, {"pairs": {}})
                c = counts_with_unmatched(one_level(refs[case], anchor),
                                          one_level(preds[arm][case], anchor))
                manifest_row.update({
                    f"{arm}_raw_claims": len(level["pairs"]),
                    f"{arm}_resolved_claims": sum(bool(x) for x in level["pairs"].values()),
                    f"{arm}_true_positive_claims": c["true_positive_claims"],
                    f"{arm}_covered_target_pairs": c["covered_target_pairs"],
                })
            manifest_rows.append(manifest_row)
    with MANIFEST_OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    def delta_stats(rows: list[dict]) -> dict:
        values = np.asarray([r["absolute_difference"] for r in rows], dtype=float)
        return {"n": len(rows), "exact": int((values == 0).sum()),
                "within_2": int((values <= 2).sum()),
                "exact_percent": float(100 * np.mean(values == 0)),
                "within_2_percent": float(100 * np.mean(values <= 2)),
                "median_absolute": float(np.median(values)),
                "p90_absolute": float(np.percentile(values, 90))}

    result["slice_selection"] = {
        "overall": delta_stats(deltas),
        "by_anchor": {a: delta_stats([r for r in deltas if r["anchor"] == a])
                      for a in ANCHORS},
        "reference_only_positions": sum(r["status"] == "reference_only" for r in manifest_rows),
        "volume_only_positions": sum(r["status"] == "volume_only" for r in manifest_rows),
        "missing_both_positions": sum(r["status"] == "missing_both" for r in manifest_rows),
        "reference_only_target_pairs": reference_only_targets,
        "rows": deltas,
    }
    for label, anchors in (("exact_z", exact), ("mismatched_z", mismatched)):
        result["slice_selection"][label] = {}
        for arm in PRIMARY_ARMS:
            rows = [counts_with_unmatched(selected(refs[case], anchors[case]),
                                          selected(preds[arm][case], anchors[case]))
                    for case in cases]
            result["slice_selection"][label][arm] = metrics(rows)

    status_counts = Counter(r["status"] for r in manifest_rows)
    assert raw_level_counts == {"reference": 244, "volume": 249}
    assert expanded_level_counts == {"reference": 249, "volume": 250}
    assert status_counts["shared"] == 249
    assert status_counts["reference_only"] == 0
    assert status_counts["volume_only"] == 1
    assert status_counts["missing_both"] == 0
    assert len(manifest_rows) == 250
    for arm in ALL_ARMS:
        source = (result["scopes"]["all_33"]["arms"] if arm in PRIMARY_ARMS
                  else result["e5_window_sensitivity"]["arms"])
        assert sum(row[f"{arm}_raw_claims"] for row in manifest_rows) == \
            source[arm]["all_claim"]["raw_claims"]
    for arm in PRIMARY_ARMS:
        pooled = result["scopes"]["all_33"]["arms"][arm]["micro"]["target_pairs"]
        assert sum(result["per_level_all_33"][a][arm]["target_pairs"] for a in ANCHORS) == pooled
        assert (result["slice_selection"]["exact_z"][arm]["target_pairs"]
                + result["slice_selection"]["mismatched_z"][arm]["target_pairs"]) == pooled
    result["top_volume_false_pairs"] = top_volume_false_pairs(refs, preds, cases)
    result["per_patient_counts_all_33"] = primary
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    summary = {
        "level_accounting": {"raw": raw_level_counts, "expanded": expanded_level_counts,
                             "statuses": dict(status_counts)},
        "primary": {arm: {"micro": result["scopes"]["all_33"]["arms"][arm]["micro"],
                          "macro_f1": result["scopes"]["all_33"]["arms"][arm]["patient_macro"]["relation_f1"],
                          "all_claim": result["scopes"]["all_33"]["arms"][arm]["all_claim"],
                          "all_claim_ci95": result["scopes"]["all_33"]["arms"][arm]["all_claim_ci95"]}
                    for arm in PRIMARY_ARMS},
        "paired": result["scopes"]["all_33"]["paired_volume_minus"],
        "coverage": result["scopes"]["direct_ts_22"]["arms"],
        "per_level_targets": {a: result["per_level_all_33"][a]["volume"]["target_pairs"]
                              for a in ANCHORS},
        "slice_overall": result["slice_selection"]["overall"],
        "output": str(OUT), "manifest": str(MANIFEST_OUT),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
