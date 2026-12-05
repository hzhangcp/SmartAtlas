"""Operational coverage checks for template-free patient-specific atlas views."""

from __future__ import annotations

from smartatlas.surgical_ontology import MODEL_RLL_CLASSES, model_segment_name


def audit_template_free_case(case):
    """Audit display coverage without claiming that technical flags are variants.

    ``case`` must provide ``graphs`` and graph-derived ``anchors`` keyed by
    ``(structure, model_class)``. Absence of a target graph node is different
    from a few sparse query predictions and must remain visible.
    """
    structures = {}
    for structure in ("artery", "vein", "airway"):
        missing, disconnected, unavailable = [], [], []
        for class_id in MODEL_RLL_CLASSES:
            anchor = case.anchors[(structure, class_id)]
            name = model_segment_name(class_id)
            if anchor is None:
                missing.append(name)
            elif anchor["status"] == "disconnected_spatial_fallback":
                disconnected.append(name)
            elif anchor["status"] != "graph_connected":
                unavailable.append(name)
        structures[structure] = {
            "missing_graph_node": missing,
            "disconnected_fallback": disconnected,
            "other_unavailable": unavailable,
        }
    missing_total = sum(len(x["missing_graph_node"]) for x in structures.values())
    disconnected_total = sum(len(x["disconnected_fallback"]) for x in structures.values())
    unavailable_total = sum(len(x["other_unavailable"]) for x in structures.values())
    if missing_total or unavailable_total:
        status = "incomplete"
        status_zh = "不完整：存在无法定位的靶段"
    elif disconnected_total:
        status = "limited"
        status_zh = "受限：存在非图连通锚点"
    else:
        status = "displayable_unverified"
        status_zh = "可生成病例图；解剖未验证"
    return {
        "status": status,
        "status_zh": status_zh,
        "structures": structures,
        "missing_total": missing_total,
        "disconnected_total": disconnected_total,
        "other_unavailable_total": unavailable_total,
        "technical_failure_is_not_anatomical_variant": True,
        "anatomical_variant_validated": False,
    }
