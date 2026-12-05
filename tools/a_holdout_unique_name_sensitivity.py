"""Unique-canonical-name sensitivity on the reconciled 50-patient holdout.

Only raw names resolving to exactly one canonical class are scored as resolved.
Multi-candidate/coarse names remain raw claims but count as unresolved failures
in all-claim precision. Uses cached outputs only; no GPU or API call.
"""
import json

from tools.a_holdout_anchor_reconcile import evaluate_scope, expand_levels
from tools.a_holdout_coverage_analysis import paired_differences
from tools.a_independent_holdout import MANIFEST, ROOT, prediction_levels
from tools.a_holdout_reference_slice_arm import (
    prediction_levels_unique, reference_levels_cached,
)

OUT = ROOT / "unique_name_sensitivity.json"
ARMS = ("volume", "e5", "template")


def main():
    cases = json.loads(MANIFEST.read_text())["cases"]
    refs = {case: expand_levels(reference_levels_cached(case)) for case in cases}
    unique_preds = {arm: {case: expand_levels(prediction_levels_unique(case, arm))
                          for case in cases} for arm in ARMS}
    standard_preds = {arm: {case: expand_levels(prediction_levels(case, arm))
                            for case in cases} for arm in ARMS}
    unique, unique_per_case = evaluate_scope(refs, unique_preds, cases, None, ARMS)
    _, standard_per_case = evaluate_scope(refs, standard_preds, cases, None, ARMS)
    result = {
        "experiment": "Reconciled independent-holdout unique-canonical-name sensitivity",
        "no_api_calls": True,
        "no_gpu": True,
        "definition": "Both raw names must resolve to exactly one canonical class. Multi-candidate/coarse names are unresolved and enter the all-claim denominator as failures.",
        "arms": unique["arms"],
        "paired_unique_minus_standard": {},
    }
    for arm in ARMS:
        result["paired_unique_minus_standard"][arm] = paired_differences(
            unique_per_case[arm], standard_per_case[arm], cases)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
