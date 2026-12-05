"""Post-audit displayed-slice filtering of structured adjacency fields.

Only adjacent_to entries are filtered. Free-text fields, structure names, and
summaries remain unchanged. Claims absent from the actual displayed TS-slice
2D fact list are removed. The original and shared-reference arms are evaluated
before and after filtering using the reconciled patient x proxy protocol.
No API call, segmentation rerun, or GPU is used.
"""
from __future__ import annotations

import copy
import json
from collections import Counter

import numpy as np

from tools.a_holdout_anchor_reconcile import evaluate_scope, expand_levels
from tools.a_holdout_coverage_analysis import paired_differences
from tools.a_independent_holdout import (
    MANIFEST, ROOT, pair_key, prediction_levels, resolved_pair, write_json,
)
from tools.a_holdout_reference_slice_arm import reference_levels_cached

ARMS = {"volume": "volume_filtered_2d",
        "volume_reference_slice": "volume_reference_slice_filtered_2d"}
OUT = ROOT / "filtered_output_results.json"


def filter_case(case: str, source_arm: str, target_arm: str) -> dict:
    out = ROOT / target_arm / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    source = json.loads((ROOT / source_arm / f"{case}.json").read_text())
    output = copy.deepcopy(source)
    output["design"] = "Post-audit displayed-slice 2D filter; only adjacent_to is modified"
    output["source_arm"] = source_arm
    output["filter"] = {"rule": "Retain only adjacent_to entries present in the displayed TS-slice 2D facts",
                        "free_text_modified": False}
    for item in output["slices"]:
        facts = {pair_key(*pair) for pair in item["geometry_touching_pairs"]}
        for structure in item["llm"]["result"].get("structures", []):
            source_name = str(structure.get("name", ""))
            retained = []
            for raw_partner in structure.get("adjacent_to", []) or []:
                if resolved_pair(source_name, str(raw_partner)) & facts:
                    retained.append(raw_partner)
            structure["adjacent_to"] = retained
    write_json(out, output)
    return output


def main() -> None:
    cases = json.loads(MANIFEST.read_text())["cases"]
    for case in cases:
        for source, target in ARMS.items():
            filter_case(case, source, target)
    refs = {case: expand_levels(reference_levels_cached(case)) for case in cases}
    source_arms = tuple(ARMS)
    filtered_arms = tuple(ARMS.values())
    all_arms = source_arms + filtered_arms
    preds = {arm: {case: expand_levels(prediction_levels(case, arm)) for case in cases}
             for arm in all_arms}
    result, per_case = evaluate_scope(refs, preds, cases, None, all_arms)
    output = {"experiment": "Post-audit displayed-slice filtering evaluation",
              "no_api_calls": True, "no_gpu": True, "n_patients": 50,
              "filter_scope": "Only structured adjacent_to entries; free text, names, and summaries unchanged",
              "arms": result["arms"], "paired_filtered_minus_unfiltered": {},
              "retention": {}, "per_patient_counts": per_case}
    for source, filtered in ARMS.items():
        output["paired_filtered_minus_unfiltered"][source] = paired_differences(
            per_case[filtered], per_case[source], cases)
        before = result["arms"][source]["all_claim"]["raw_claims"]
        after = result["arms"][filtered]["all_claim"]["raw_claims"]
        output["retention"][source] = {"before": before, "after": after,
                                       "retained_fraction": after / before,
                                       "removed": before - after}
        assert all(item["llm"]["result"].get("structures") is not None
                   for case in cases
                   for item in json.loads((ROOT / filtered / f"{case}.json").read_text())["slices"])
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"arms": {arm: result["arms"][arm]["micro"] for arm in all_arms},
                      "retention": output["retention"],
                      "paired": output["paired_filtered_minus_unfiltered"]},
                     ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
