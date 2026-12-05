"""Audit SmartAtlas claims on the actual displayed TS slice and in 3D.

Uses the frozen 50-patient volume outputs and generation masks. Each raw
unordered claim is evaluated once against (i) the 2D fact list on the displayed
slice and (ii) one-voxel 3D contact. Flags are counted, not removed. No API call
or raw-output modification.
"""
import json
from pathlib import Path

import numpy as np

from smartatlas.atlas_pipeline import load_case
from smartatlas.evaluate import touching_3d
from tools.a_independent_holdout import MANIFEST, ROOT, SEED, pair_key, resolved_pair

OUT = ROOT / "displayed_slice_audit.json"


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def main():
    cases = json.loads(MANIFEST.read_text())["cases"]
    per_case, examples = {}, []
    for index, case in enumerate(cases, 1):
        data = json.loads((ROOT / "volume" / f"{case}.json").read_text())
        fixed = ROOT / "fixed_input" / f"{case}.nii.gz"
        _, masks, _ = load_case(str(fixed), str(ROOT / "ts_infer" / case), "ts",
                                load_volume=False)
        rows = []
        for item in data["slices"]:
            z = int(item["slice"])
            facts = {pair_key(*p) for p in item["geometry_touching_pairs"]}
            seen = set()
            for structure in item["llm"]["result"].get("structures", []):
                source = str(structure.get("name", ""))
                for target in structure.get("adjacent_to", []) or []:
                    raw = pair_key(source, str(target))
                    if raw in seen:
                        continue
                    seen.add(raw)
                    candidates = resolved_pair(*raw)
                    hit2d = bool(candidates & facts)
                    hit3d = any(a in masks and b in masks and touching_3d(masks[a], masks[b])
                                for a, b in candidates)
                    decidable3d = any(a in masks and b in masks for a, b in candidates)
                    row = {"case": case, "anchor": item["anchor"], "slice": z,
                           "raw_pair": list(raw), "resolved_candidates": sorted(candidates),
                           "resolved": bool(candidates), "touching_2d_displayed": hit2d,
                           "decidable_3d": decidable3d, "touching_3d": hit3d,
                           "pass_3d_fail_2d": bool(hit3d and not hit2d)}
                    rows.append(row)
                    if row["pass_3d_fail_2d"] and len(examples) < 100:
                        examples.append(row)
        per_case[case] = {
            "raw_claims": len(rows),
            "unresolved_claims": sum(not r["resolved"] for r in rows),
            "touching_2d_displayed": sum(r["touching_2d_displayed"] for r in rows),
            "decidable_3d": sum(r["decidable_3d"] for r in rows),
            "touching_3d": sum(r["touching_3d"] for r in rows),
            "pass_3d_fail_2d": sum(r["pass_3d_fail_2d"] for r in rows),
        }
        if index % 10 == 0:
            print(f"{index}/{len(cases)} cases", flush=True)

    def estimate(selected, numerator, denominator):
        n = sum(per_case[c][numerator] for c in selected)
        d = sum(per_case[c][denominator] for c in selected)
        return rate(n, d)

    rng = np.random.default_rng(SEED)
    boot = {key: [] for key in ("2d_pass_per_raw", "3d_pass_per_raw",
                                "pass3d_fail2d_per_raw", "pass3d_fail2d_per_3d_pass")}
    for _ in range(10_000):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        boot["2d_pass_per_raw"].append(estimate(sampled, "touching_2d_displayed", "raw_claims"))
        boot["3d_pass_per_raw"].append(estimate(sampled, "touching_3d", "raw_claims"))
        boot["pass3d_fail2d_per_raw"].append(estimate(sampled, "pass_3d_fail_2d", "raw_claims"))
        value = estimate(sampled, "pass_3d_fail_2d", "touching_3d")
        if value is not None:
            boot["pass3d_fail2d_per_3d_pass"].append(value)
    total = {key: sum(row[key] for row in per_case.values()) for key in next(iter(per_case.values()))}
    result = {
        "experiment": "Independent-holdout displayed-slice versus whole-volume self-audit",
        "no_api_calls": True,
        "raw_outputs_modified": False,
        "n_patients": 50,
        "definition": "Each raw unordered adjacency claim counted once; 2D against the actual displayed TS-slice fact list, 3D against one-voxel whole-volume TS contact.",
        "delivery_behavior": "Violations are flagged rather than removed; structured adjacency fields remain in the delivered JSON. Free-text spatial_note, teaching_note, and slice_summary are not automatically verified.",
        "total_counts": total,
        "rates": {
            "2d_pass_per_raw": estimate(cases, "touching_2d_displayed", "raw_claims"),
            "3d_pass_per_raw": estimate(cases, "touching_3d", "raw_claims"),
            "pass3d_fail2d_per_raw": estimate(cases, "pass_3d_fail_2d", "raw_claims"),
            "pass3d_fail2d_per_3d_pass": estimate(cases, "pass_3d_fail_2d", "touching_3d"),
        },
        "patient_cluster_ci95": {key: [float(np.percentile(values, q)) for q in (2.5, 97.5)]
                                 for key, values in boot.items()},
        "per_patient_counts": per_case,
        "representative_pass3d_fail2d": examples[:20],
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("total_counts", "rates", "patient_cluster_ci95")},
                     ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
