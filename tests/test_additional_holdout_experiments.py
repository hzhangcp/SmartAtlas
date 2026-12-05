import numpy as np

from tools.a_holdout_freetext_direction_audit import refine_claim_grammar, verify_displayed
from tools.a_holdout_geometry_ablation import no_geometry_prompts


def test_displayed_direction_verification_and_deadzone():
    centroids = {"a": np.array([0.0, 10.0]), "b": np.array([0.0, 0.0])}
    claim = {"subject": "a", "object": "b", "dir_cat": "anterior"}
    assert verify_displayed(claim, centroids)[0] == "true"
    claim["dir_cat"] = "posterior"
    assert verify_displayed(claim, centroids)[0] == "false"
    centroids["a"] = np.array([0.0, 4.0])
    claim["dir_cat"] = "anterior"
    assert verify_displayed(claim, centroids)[0] == "ambiguous"


def test_axial_audit_does_not_judge_superior_inferior():
    claim = {"subject": "a", "object": "b", "dir_cat": "superior"}
    assert verify_displayed(claim, {})[0] == "not_assessed_axial"


def test_no_geometry_prompt_discloses_missing_facts():
    system, user = no_geometry_prompts([{"name": "trachea", "centroid_px": [1, 2]}])
    assert "没有提供几何引擎" in system
    assert "trachea" in user
    assert "adjacent_to" in user


def test_inverted_subject_is_swapped():
    claim = {"clause": "心脏位于其右侧，", "dir_word": "右侧",
             "subject": "lung_upper_lobe_left", "object": "heart",
             "field_subject": "lung_upper_lobe_left"}
    assert refine_claim_grammar(claim) is None
    assert claim["subject"] == "heart"
    assert claim["object"] == "lung_upper_lobe_left"


def test_directional_noun_modifier_is_not_a_relation():
    claim = {"clause": "右侧头臂静脉的识别可通过其位置确认。",
             "dir_word": "右侧", "subject": "brachiocephalic_vein_right",
             "object": "lung_upper_lobe_right", "field_subject": "brachiocephalic_vein_right"}
    assert refine_claim_grammar(claim) == "non_relational_modifier"
