"""Post-freeze sensitivity analyses requested during manuscript review.

Reads existing caches only. The holdout and external-cohort analyses are fast;
the optional Dice analysis reads the original masks but runs no segmentation or
LLM calls. Frozen result files are never overwritten.

Usage:
  PYTHONPATH=. .venv/bin/python tools/a_revision_sensitivity.py --phase quick
  PYTHONPATH=. .venv/bin/python tools/a_revision_sensitivity.py --phase dice
  PYTHONPATH=. .venv/bin/python tools/a_revision_sensitivity.py --phase all
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from smartatlas.vocab import CANONICAL
from tools.a_statistical_audit import CORE, cluster_boot, patient_groups, read_dice

OUT = Path("results/a_revision_sensitivity.json")
SEED = 42
N_BOOT = 10_000
ARMS = ("volume", "e5", "template")


def wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(center - half), float(center + half)]


def all_claim_precision(rows: list[dict]) -> float:
    raw = sum(r["predicted_pairs"] + r["unresolved_claims"] for r in rows)
    return sum(r["true_positive_claims"] for r in rows) / raw if raw else 0.0


def holdout_all_claims() -> dict:
    frozen = json.loads(Path("data/holdout_a/results.json").read_text())
    cases = list(frozen["arms"]["volume"]["per_patient_counts"])
    assert len(cases) == len(set(cases)) == 50
    rows = {arm: frozen["arms"][arm]["per_patient_counts"] for arm in ARMS}
    result = {"definition": (
        "Every raw unordered adjacency claim enters the precision denominator. "
        "Unresolved claims count as failures. In the fixed-reference 2D analysis, "
        "every resolved pair is decidable against the reference relation set; "
        "therefore undecidable resolved pairs are zero. Recall is unchanged."
    ), "arms": {}, "paired_volume_minus": {}}
    rng = np.random.default_rng(SEED)
    for arm in ARMS:
        values = list(rows[arm].values())
        total = {key: sum(r[key] for r in values) for key in (
            "target_pairs", "predicted_pairs", "true_positive_claims",
            "covered_target_pairs", "unresolved_claims")}
        raw = total["predicted_pairs"] + total["unresolved_claims"]
        boot = []
        for _ in range(N_BOOT):
            sampled = rng.choice(cases, len(cases), replace=True).tolist()
            boot.append(all_claim_precision([rows[arm][c] for c in sampled]))
        result["arms"][arm] = {
            "raw_claims": raw,
            "resolved_claims": total["predicted_pairs"],
            "unresolved_claims": total["unresolved_claims"],
            "undecidable_resolved_claims": 0,
            "true_positive_claims": total["true_positive_claims"],
            "false_positive_resolved_claims": total["predicted_pairs"] - total["true_positive_claims"],
            "all_claim_failures": raw - total["true_positive_claims"],
            "reference_target_pairs": total["target_pairs"],
            "covered_target_pairs": total["covered_target_pairs"],
            "all_claim_precision": all_claim_precision(values),
            "all_claim_precision_ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
            "patients_with_zero_target_pairs": sum(r["target_pairs"] == 0 for r in values),
            "patients_with_zero_resolved_claims": sum(r["predicted_pairs"] == 0 for r in values),
        }
    for other in ("e5", "template"):
        diffs = []
        for _ in range(N_BOOT):
            sampled = rng.choice(cases, len(cases), replace=True).tolist()
            diffs.append(all_claim_precision([rows["volume"][c] for c in sampled])
                         - all_claim_precision([rows[other][c] for c in sampled]))
        point = (result["arms"]["volume"]["all_claim_precision"]
                 - result["arms"][other]["all_claim_precision"])
        result["paired_volume_minus"][other] = {
            "all_claim_precision_diff_pp": 100 * point,
            "all_claim_precision_diff_ci95_pp": [
                100 * float(np.percentile(diffs, q)) for q in (2.5, 97.5)],
        }
    result["macro_applicability"] = {
        "n_patients": 50,
        "all_patients_have_reference_targets": all(
            r["target_pairs"] > 0 for arm in ARMS for r in rows[arm].values()),
        "all_patients_have_resolved_claims": all(
            r["predicted_pairs"] > 0 for arm in ARMS for r in rows[arm].values()),
        "interpretation": (
            "No patient-level precision, recall, or F1 division is undefined in "
            "the primary three-arm holdout; the zero-division convention does "
            "not alter these patient-macro estimates."
        ),
    }
    return result


def external_all_cohort() -> dict:
    coverage = list(csv.DictReader(open("data/coverage.csv")))
    included = [r for r in coverage if all(r.get(c, "0") not in ("0", "") for c in CORE)]
    excluded = [r for r in coverage if r not in included]
    missing = Counter(c for r in excluded for c in CORE if r.get(c, "0") in ("0", ""))
    processed = list(csv.DictReader(open("data/ts_external/per_case.csv")))
    assert len(coverage) == 1228 and len(included) == len(processed) == 638
    anchors = ("thoracic_inlet", "aortic_arch", "ap_window", "carina", "hilum_heart")
    successful = [r for r in processed if r["status"] == "ok"
                  and all(r[f"has_{a}"] == "1" for a in anchors)
                  and r["ordering_monotonic"] == "1"]
    return {
        "source_cases": len(coverage),
        "evaluable_complete_core_cases": len(included),
        "not_evaluable_incomplete_core_cases": len(excluded),
        "successful_cases": len(successful),
        "included_case_success": len(successful) / len(included),
        "included_case_success_wilson_ci95": wilson(len(successful), len(included)),
        "all_cohort_conservative_success": len(successful) / len(coverage),
        "all_cohort_conservative_success_wilson_ci95": wilson(len(successful), len(coverage)),
        "all_cohort_definition": (
            "The 590 cases without all ten required masks are counted as "
            "unsuccessful for a conservative whole-cohort applicability summary; "
            "they were not observed processing failures."
        ),
        "missing_core_counts_among_not_evaluable": dict(missing),
    }


def _mask(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asanyarray(nib.load(path).dataobj) > 0.5


def _radgenome_mask_dir(case: str) -> Path:
    return Path("data/RadGenome/dataset/valid_anatomy_mask") / f"seg_{case}"


def _dice_records(rows: dict[str, dict], cases: list[str], ts_root: str,
                  structures: list[str]) -> dict[str, dict]:
    records = {}
    for index, case in enumerate(cases, 1):
        values = {}
        for structure in structures:
            names = CANONICAL[structure]
            reference_path = _radgenome_mask_dir(case) / f"{names['rg']}.nii.gz"
            prediction_path = Path(ts_root) / case / f"{names['ts']}.nii.gz"
            reference = _mask(reference_path)
            if reference.any():
                values[structure] = {"status": "reference_present",
                                     "dice": float(rows[case][structure])}
            else:
                prediction = _mask(prediction_path)
                if prediction.shape != reference.shape:
                    shape = tuple(max(a, b) for a, b in zip(prediction.shape, reference.shape))
                    assert all(abs(a - b) <= 1 for a, b in zip(prediction.shape, reference.shape))
                    padded = np.zeros(shape, dtype=bool)
                    padded[tuple(slice(0, s) for s in prediction.shape)] = prediction
                    prediction = padded
                status = "correct_absence" if not prediction.any() else "false_positive_empty_reference"
                values[structure] = {"status": status, "dice": None}
        records[case] = values
        if index % 10 == 0 or index == len(cases):
            print(f"Dice absence audit: {ts_root} {index}/{len(cases)}", flush=True)
    return records


def _reference_present_mean(records: dict[str, dict], cases: list[str]) -> float:
    values = [item["dice"] for case in cases for item in records[case].values()
              if item["status"] == "reference_present"]
    return float(np.mean(values))


def _paired_present_difference(native: dict[str, dict], video: dict[str, dict],
                               cases: list[str]) -> float:
    values = []
    for case in cases:
        for structure in native[case]:
            a, b = native[case][structure], video[case][structure]
            if a["status"] == b["status"] == "reference_present":
                values.append(a["dice"] - b["dice"])
    return float(np.mean(values))


def dice_absence_audit() -> dict:
    native_rows = read_dice("data/ts_infer/_dice_summary.csv")
    video_rows = read_dice("data/ts_video_recon/_dice_summary.csv")
    native_cases = sorted(native_rows)
    shared_cases = sorted(set(native_rows) & set(video_rows))
    structures = sorted(s for s in native_rows[shared_cases[0]]
                        if s not in ("case", "mean_dice")
                        and all(r.get(s) not in (None, "") for r in native_rows.values())
                        and all(r.get(s) not in (None, "") for r in video_rows.values()))
    assert len(native_cases) == 100 and len(shared_cases) == 20 and len(structures) == 13
    native = _dice_records(native_rows, native_cases, "data/ts_infer", structures)
    video = _dice_records(video_rows, shared_cases, "data/ts_video_recon", structures)
    native_mean = _reference_present_mean(native, native_cases)
    native_ci = cluster_boot(native_cases, lambda cases: _reference_present_mean(native, cases))
    video_mean = _reference_present_mean(video, shared_cases)
    paired = _paired_present_difference(native, video, shared_cases)
    paired_ci = cluster_boot(shared_cases,
                             lambda cases: _paired_present_difference(native, video, cases))
    output = {
        "definition": (
            "Dice is averaged over case-structure pairs with a non-empty reference "
            "mask. Empty-reference pairs are excluded from Dice and reported as "
            "correct absence (both masks empty) or false-positive presence. This "
            "avoids assigning Dice=0 to correct joint absence."
        ),
        "structures": structures,
        "native_reference_present_dice": native_mean,
        "native_reference_present_dice_patient_ci95": native_ci,
        "shared_native_reference_present_dice": _reference_present_mean(native, shared_cases),
        "shared_video_reference_present_dice": video_mean,
        "paired_native_minus_video_reference_present": paired,
        "paired_native_minus_video_reference_present_patient_ci95": paired_ci,
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
        "arms": {},
        "per_structure": {},
    }
    for arm, records, cases in (("native_100", native, native_cases),
                                ("native_shared_20", native, shared_cases),
                                ("video_shared_20", video, shared_cases)):
        statuses = Counter(item["status"] for case in cases for item in records[case].values())
        output["arms"][arm] = {"n_case_structure_pairs": sum(statuses.values()),
                               "status_counts": dict(statuses)}
    for structure in structures:
        output["per_structure"][structure] = {}
        for arm, records, cases in (("native_100", native, native_cases),
                                    ("native_shared_20", native, shared_cases),
                                    ("video_shared_20", video, shared_cases)):
            items = [records[case][structure] for case in cases]
            present = [x["dice"] for x in items if x["status"] == "reference_present"]
            output["per_structure"][structure][arm] = {
                "reference_present_n": len(present),
                "reference_present_dice": float(np.mean(present)) if present else None,
                "empty_reference_status_counts": dict(Counter(
                    x["status"] for x in items if x["status"] != "reference_present")),
            }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("quick", "dice", "all"), default="quick")
    args = parser.parse_args()
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    if args.phase in ("quick", "all"):
        result["holdout_all_claims"] = holdout_all_claims()
        result["external_all_cohort"] = external_all_cohort()
    if args.phase in ("dice", "all"):
        result["dice_absence_sensitivity"] = dice_absence_audit()
    result["no_api_calls"] = True
    result["frozen_results_overwritten"] = False
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
