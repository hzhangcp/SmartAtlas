"""Editorial rules for textbook reuse versus patient-specific ink redraw."""

from __future__ import annotations

# These steps require patient-specific target/preserved branch geometry rather
# than only a generic operative-field composition.
PATIENT_SPECIFIC_STEPS = {3, 7, 8, 9, 10}


def step_display_decision(step_number, structure, audit):
    """Return reuse/redraw mode and an explicit, non-clinical-match rationale."""
    structure_audit = audit["structures"][structure]
    failures = {
        "missing": structure_audit["missing_graph_node"],
        "disconnected": structure_audit["disconnected_fallback"],
        "unavailable": structure_audit["other_unavailable"],
    }
    if any(failures.values()):
        return {
            "mode": "redraw_ink",
            "reason": "靶结构缺类/断连，教材不能修复；以本例路径补绘并保留告警",
            "technical_failures": failures,
            "textbook_anatomical_match_claimed": False,
        }
    if step_number in PATIENT_SPECIFIC_STEPS:
        return {
            "mode": "redraw_ink",
            "reason": "靶分支与保留分支需要本例个体化构图，采用黑白手绘补绘",
            "technical_failures": failures,
            "textbook_anatomical_match_claimed": False,
        }
    return {
        "mode": "reuse_textbook",
        "reason": "教材覆盖该步通用术野构图；仅作标准参照，不冒充本例解剖",
        "technical_failures": failures,
        "textbook_anatomical_match_claimed": False,
    }
