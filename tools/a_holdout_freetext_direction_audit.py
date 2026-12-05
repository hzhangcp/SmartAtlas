"""Conservative free-text direction audit on actual displayed TS slices.

Extracts explicit directional claims with the previously tested rule parser and
verifies left/right/anterior/posterior/medial/lateral against TS mask centroids
on the exact displayed slice. Superior/inferior claims are reported but not
judged from a single axial slice. A +/-5-pixel dead zone is ambiguous. Results
are rule-detectable text/TS inconsistencies, not expert text validation.

Run: PYTHONPATH=. python tools/a_holdout_freetext_direction_audit.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from smartatlas.atlas_pipeline import load_case
from tools.audit_freetext_direction import (
    build_synonym_table, compile_dir_regex, compile_structure_regex, extract_claims,
)
from tools.a_independent_holdout import MANIFEST, ROOT

ARMS = {"volume": "volume", "shared_reference": "volume_reference_slice"}
OUT = ROOT / "freetext_direction_audit.jsonl"
SUMMARY = ROOT / "freetext_direction_summary.json"
DEADZONE_PX = 5.0


def refine_claim_grammar(claim):
    """Handle explicit inversion and noun-modifier false positives.

    ``A位于其右侧`` means A is right of the field subject, not the reverse.
    Direction words in ``右侧头臂静脉的识别`` or ``距离右侧头臂干`` modify the
    structure noun and are not relational claims.
    """
    clause = claim["clause"]
    word = claim["dir_word"]
    match = re.search(re.escape(word), clause, re.IGNORECASE)
    if not match:
        return "unverifiable"
    prefix = clause[:match.start()].strip()
    suffix = clause[match.end():].strip()
    compact_prefix = re.sub(r"\s+", "", prefix)
    if re.search(r"(?:位于|在)其$", compact_prefix) and claim.get("object") and claim.get("field_subject"):
        claim["subject"], claim["object"] = claim["object"], claim["field_subject"]
        claim["grammar_refinement"] = "inverted_subject_swapped"
    relational_suffix = suffix.startswith(("邻近", "靠近", "接近", "与", "和", "可见", "位于", "在",
                                           "，", "。", "；", "（", "("))
    if (re.search(r"(?:距离|相距|距)$", compact_prefix)
            or (compact_prefix in ("", "通常", "一般") and suffix and not relational_suffix)):
        claim["grammar_refinement"] = "non_relational_noun_modifier"
        return "non_relational_modifier"
    return None


def verify_displayed(claim, centroids):
    a, b, category = claim["subject"], claim["object"], claim["dir_cat"]
    if category in ("superior", "inferior"):
        return "not_assessed_axial", None
    if not a or not b:
        return "unverifiable", None
    if a not in centroids or b not in centroids:
        return "mask_missing", None
    diff = centroids[a] - centroids[b]
    checks = {"anterior": diff[1], "posterior": -diff[1],
              "right": diff[0], "left": -diff[0]}
    if category in checks:
        distance = float(checks[category])
    else:
        midline_source = "spinal_cord" if "spinal_cord" in centroids else None
        if midline_source is None:
            return "mask_missing", None
        midline = centroids[midline_source][0]
        da, db = abs(centroids[a][0] - midline), abs(centroids[b][0] - midline)
        distance = float(db - da if category == "medial" else da - db)
    if distance > DEADZONE_PX:
        return "true", round(distance, 1)
    if distance < -DEADZONE_PX:
        return "false", round(distance, 1)
    return "ambiguous", round(distance, 1)


def aggregate(claims, cases):
    verdicts = Counter(c["verdict"] for c in claims)
    per_case = defaultdict(lambda: {"verifiable": 0, "errors": 0})
    for claim in claims:
        if claim["verdict"] in ("true", "false"):
            per_case[claim["case"]]["verifiable"] += 1
            per_case[claim["case"]]["errors"] += int(claim["verdict"] == "false")
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(10_000):
        sampled = rng.choice(cases, len(cases), replace=True).tolist()
        verifiable = sum(per_case[c]["verifiable"] for c in sampled)
        errors = sum(per_case[c]["errors"] for c in sampled)
        if verifiable:
            boot.append(errors / verifiable)
    verifiable = verdicts["true"] + verdicts["false"]
    errors = verdicts["false"]
    return {"claims": len(claims), "verdict_counts": dict(verdicts),
            "verifiable": verifiable, "errors": errors,
            "error_rate": errors / verifiable if verifiable else None,
            "error_rate_patient_cluster_ci95": ([float(np.percentile(boot, q)) for q in (2.5, 97.5)]
                                                if boot else None),
            "by_field": {field: dict(Counter(c["verdict"] for c in claims if c["field"] == field))
                         for field in sorted({c["field"] for c in claims})}}


def main():
    cases = json.loads(MANIFEST.read_text())["cases"]
    table = build_synonym_table()
    struct_pat, owners = compile_structure_regex(table)
    dir_pat, dir_cats, dir_words = compile_dir_regex()
    all_claims = {arm: [] for arm in ARMS}
    sanity = {"left_lung_left_of_right_lung": [0, 0],
              "sternum_anterior_to_spinal_cord": [0, 0]}
    for index, case in enumerate(cases, 1):
        fixed = ROOT / "fixed_input" / f"{case}.nii.gz"
        _, masks, _ = load_case(str(fixed), str(ROOT / "ts_infer" / case), "ts",
                                load_volume=False)
        arm_data = {arm: json.loads((ROOT / directory / f"{case}.json").read_text())
                    for arm, directory in ARMS.items()}
        zs = {int(item["slice"]) for data in arm_data.values() for item in data["slices"]}
        centroid_cache = {}
        for z in zs:
            centroids = {name: np.argwhere(mask[:, :, z]).mean(axis=0)
                         for name, mask in masks.items() if mask[:, :, z].any()}
            centroid_cache[z] = centroids
            if "lung_lower_lobe_left" in centroids and "lung_lower_lobe_right" in centroids:
                sanity["left_lung_left_of_right_lung"][0] += int(
                    centroids["lung_lower_lobe_left"][0] < centroids["lung_lower_lobe_right"][0])
                sanity["left_lung_left_of_right_lung"][1] += 1
            if "sternum" in centroids and "spinal_cord" in centroids:
                sanity["sternum_anterior_to_spinal_cord"][0] += int(
                    centroids["sternum"][1] > centroids["spinal_cord"][1])
                sanity["sternum_anterior_to_spinal_cord"][1] += 1
        for arm, data in arm_data.items():
            for item in data["slices"]:
                z = int(item["slice"])
                fields = [("slice_summary", item["llm"]["result"].get("slice_summary") or "", None)]
                for structure in item["llm"]["result"].get("structures", []):
                    name = structure.get("name") if isinstance(structure.get("name"), str) else None
                    fields.append(("spatial_note", structure.get("spatial_note") or "", name))
                    fields.append(("teaching_note", structure.get("teaching_note") or "", name))
                for field, text, subject in fields:
                    for claim in extract_claims(text, field, subject, case, z,
                                                struct_pat, owners, dir_pat,
                                                dir_cats, dir_words):
                        claim["arm"] = arm
                        claim["anchor"] = item["anchor"]
                        grammar_verdict = refine_claim_grammar(claim)
                        if grammar_verdict:
                            verdict, margin = grammar_verdict, None
                        else:
                            verdict, margin = verify_displayed(claim, centroid_cache[z])
                        claim["verdict"], claim["margin_px"] = verdict, margin
                        all_claims[arm].append(claim)
        if index % 10 == 0:
            print(f"{index}/{len(cases)} cases", flush=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for arm in ARMS:
            for claim in all_claims[arm]:
                handle.write(json.dumps(claim, ensure_ascii=False) + "\n")
    summary = {"experiment": "Independent-holdout free-text direction audit on displayed TS slices",
               "no_api_calls": True, "no_gpu": True,
               "definition": "Conservative explicit-direction parser with inversion handling and noun-modifier exclusion; left/right/anterior/posterior/medial/lateral verified against displayed TS centroids; +/-5 px ambiguous; superior/inferior not assessed from one axial slice.",
               "interpretation": "Rule-detectable text/TS inconsistencies, not complete free-text validation or expert anatomical correctness.",
               "sanity_check": {key: {"pass": value[0], "n": value[1]} for key, value in sanity.items()},
               "arms": {arm: aggregate(all_claims[arm], cases) for arm in ARMS},
               "claims_file": str(OUT)}
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for arm in ARMS:
        print(f"\n{arm} false examples:")
        for claim in [c for c in all_claims[arm] if c["verdict"] == "false"][:30]:
            print(json.dumps(claim, ensure_ascii=False))


if __name__ == "__main__":
    main()
