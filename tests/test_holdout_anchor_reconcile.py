from tools.a_holdout_anchor_reconcile import (
    all_claim_precision,
    counts_with_unmatched,
    expand_levels,
)


def test_expand_merged_anchor_shares_level_with_each_component():
    level = {"structures": {"trachea"}, "pairs": set()}
    expanded = expand_levels({"ap_window+carina": level})
    assert set(expanded) == {"ap_window", "carina"}
    assert expanded["ap_window"] is level
    assert expanded["carina"] is level


def test_ts_only_claim_is_undecidable_but_enters_all_claim_denominator():
    reference = {"carina": {"structures": {"trachea"},
                            "pairs": {("esophagus", "trachea")}}}
    prediction = {
        "carina": {"structures": set(), "pairs": {}},
        "ap_window": {"structures": set(),
                      "pairs": {("raw_a", "raw_b"): {("aorta", "heart")}}},
    }
    row = counts_with_unmatched(reference, prediction)
    assert row["predicted_pairs"] == 0
    assert row["unmatched_anchor_raw_claims"] == 1
    assert row["unmatched_anchor_resolved_claims"] == 1
    assert all_claim_precision([row]) == 0.0
