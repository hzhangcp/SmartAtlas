import numpy as np

from tools.a_revision_sensitivity import (
    _paired_present_difference,
    _reference_present_mean,
    all_claim_precision,
    wilson,
)


def test_all_claim_precision_counts_unresolved_as_failures():
    rows = [{"predicted_pairs": 8, "unresolved_claims": 2, "true_positive_claims": 5}]
    assert all_claim_precision(rows) == 0.5


def test_wilson_interval_contains_observed_proportion():
    lo, hi = wilson(624, 1228)
    assert np.isclose(lo, 0.4801999948401137)
    assert np.isclose(hi, 0.5360358607213211)
    assert lo < 624 / 1228 < hi


def test_reference_present_dice_excludes_and_separates_empty_references():
    records = {
        "case1": {
            "a": {"status": "reference_present", "dice": 0.8},
            "b": {"status": "correct_absence", "dice": None},
        },
        "case2": {
            "a": {"status": "reference_present", "dice": 0.4},
            "b": {"status": "false_positive_empty_reference", "dice": None},
        },
    }
    assert np.isclose(_reference_present_mean(records, ["case1", "case2"]), 0.6)
    assert _paired_present_difference(records, records, ["case1", "case2"]) == 0.0
