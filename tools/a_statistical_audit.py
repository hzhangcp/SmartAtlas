"""A：Dice 患者聚类、外部队列筛选流程与漂移口径轻量审计。零 API。"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("results/a_statistical_audit.json")
SEED = 42
N_BOOT = 10_000
# 使用与 run_ts_external.py 完全相同的十类核心集合。
CORE = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
        "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea", "heart",
        "aorta", "esophagus", "superior_vena_cava"]


def patient(case):
    return re.match(r"valid_(\d+)_", case).group(1)


def read_dice(path):
    return {r["case"]: r for r in csv.DictReader(open(path))}


def patient_groups(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[patient(case)].append(case)
    return dict(groups)


def mean_native(rows, structures, cases):
    return float(np.mean([float(rows[c][s]) for c in cases for s in structures]))


def mean_difference(native, video, structures, cases):
    return float(np.mean([float(native[c][s]) - float(video[c][s])
                          for c in cases for s in structures]))


def cluster_boot(cases, estimator):
    groups = patient_groups(cases)
    patients = sorted(groups)
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        selected = [c for p in rng.choice(patients, len(patients), replace=True)
                    for c in groups[p]]
        values.append(estimator(selected))
    return [float(np.percentile(values, q)) for q in (2.5, 97.5)]


def dice_audit():
    native = read_dice("data/ts_infer/_dice_summary.csv")
    video = read_dice("data/ts_video_recon/_dice_summary.csv")
    shared = sorted(set(native) & set(video))
    structures = sorted(s for s in native[shared[0]] if s not in ("case", "mean_dice")
                        and all(r.get(s) not in (None, "") for r in native.values())
                        and all(r.get(s) not in (None, "") for r in video.values()))
    native_cases = sorted(native)
    native_mean = mean_native(native, structures, native_cases)
    native_ci = cluster_boot(native_cases, lambda c: mean_native(native, structures, c))
    paired = mean_difference(native, video, structures, shared)
    paired_ci = cluster_boot(shared, lambda c: mean_difference(native, video, structures, c))
    # 每患者先取平均，再对患者等权；区别于 volume/结构单元合并均值。
    patient_native = [mean_native(native, structures, cs)
                      for cs in patient_groups(native_cases).values()]
    return {
        "structures": structures, "n_structures": len(structures),
        "native": {"n_volumes": len(native_cases),
                   "n_patients": len(patient_groups(native_cases)),
                   "volume_micro_mean": native_mean,
                   "patient_cluster_ci95": native_ci,
                   "patient_macro_mean": float(np.mean(patient_native))},
        "paired_video": {"n_volumes": len(shared),
                         "n_patients": len(patient_groups(shared)),
                         "native_mean_shared": mean_native(native, structures, shared),
                         "video_mean_shared": mean_native(video, structures, shared),
                         "native_minus_video": paired,
                         "patient_cluster_ci95": paired_ci},
        "empty_empty_rule": "Existing dice_report returns 0 when both masks are empty (denominator floored at 1), not 1 or excluded; retained as conservative scoring.",
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
    }


def external_audit():
    rows = list(csv.DictReader(open("data/coverage.csv")))
    included = [r for r in rows if all(r.get(c, "0") not in ("0", "") for c in CORE)]
    excluded = [r for r in rows if r not in included]
    missing = Counter(c for r in excluded for c in CORE if r.get(c, "0") in ("0", ""))
    processed = list(csv.DictReader(open("data/ts_external/per_case.csv")))
    status = Counter(r["status"] for r in processed)
    return {
        "source_cases": len(rows), "included_complete_core": len(included),
        "excluded_incomplete_core": len(excluded),
        "excluded_reason": "At least one of ten prespecified core masks absent/empty in coverage.csv; these cases were not processed, not observed pipeline failures.",
        "missing_core_counts_among_excluded": dict(missing),
        "processed_status": dict(status),
        "interpretation": "External computational consistency only. The 2D-to-3D adjacency implication is mathematically guaranteed by nested masks and is not independent anatomical validation or a binomial accuracy experiment.",
    }


def drift_audit():
    corrected = json.loads(Path("results/a_b1_cdf_ontology.json").read_text())["arms"]
    output = {}
    for group, arm in (("gpt-4o-mini", "volume_gpt4omini"), ("gpt-4o", "volume_gpt4o")):
        values = corrected[arm]
        n_matched = values["protocol"]["n_annotations"]
        output[group] = {
            "cdf_median_including_hits_excluding_out_of_image": values["cdf_median_including_hits_excluding_out_of_image"],
            "n_cdf": values["n_cdf"],
            "out_of_image_rate": (n_matched - values["n_cdf"]) / n_matched,
            "source": "results/a_b1_cdf_ontology.json",
        }
    output["explanation"] = "Table 1 reports failure-only medians with out-of-image distances capped; the ontology-corrected CDF includes hits as zero and excludes out-of-image points."
    return output


def main():
    result = {"dice": dice_audit(), "external_cohort": external_audit(),
              "drift_calibers": drift_audit()}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
