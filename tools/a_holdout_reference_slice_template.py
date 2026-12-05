"""Deterministic template on the shared-reference-slice TS facts.

Pairs the shared-reference-slice LLM arm with a template receiving exactly the
same slices, masks, and fact lists. No API, segmentation, or GPU is used.
"""
import json

import numpy as np

from smartatlas.vocab import CANONICAL
from tools.a_holdout_anchor_reconcile import (
    all_claim_paired, evaluate_scope, expand_levels,
)
from tools.a_holdout_coverage_analysis import paired_differences
from tools.a_independent_holdout import (
    MANIFEST, ROOT, prediction_levels, write_json,
)
from tools.a_holdout_reference_slice_arm import reference_levels_cached

LLM_ARM = "volume_reference_slice"
TEMPLATE_ARM = "template_reference_slice"
ARMS = ("volume", LLM_ARM, TEMPLATE_ARM, "e5", "template")
OUT = ROOT / "reference_slice_template_results.json"


def build_template(case: str) -> dict:
    out = ROOT / TEMPLATE_ARM / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    source = json.loads((ROOT / LLM_ARM / f"{case}.json").read_text())
    rows = []
    for item in source["slices"]:
        facts = sorted({tuple(sorted(pair)) for pair in item["geometry_touching_pairs"]})
        names = set(item.get("geometry_nearest", {}))
        names.update(name for pair in facts for name in pair)
        adjacent = {name: [] for name in sorted(names)}
        for a, b in facts:
            adjacent[a].append(b)
            adjacent[b].append(a)
        structures = []
        for name in sorted(names):
            partners = sorted(adjacent[name])
            zh = CANONICAL[name]["zh"]
            spatial = ("与" + "、".join(CANONICAL[p]["zh"] for p in partners) + "相邻。"
                       if partners else "在本层 TS 事实清单中无毗邻接触关系。")
            structures.append({"name": name, "adjacent_to": partners,
                               "spatial_note": spatial,
                               "teaching_note": f"请结合连续断层识别{zh}的位置、边界及邻近关系。"})
        rows.append({"slice": item["slice"], "anchor": item["anchor"],
                     "llm": {"meta": {"model": "deterministic-template-reference-ts-v1"},
                             "result": {"structures": structures,
                                        "slice_summary": f"本层 TS 推理事实覆盖{len(names)}个结构。"}}})
    output = {"case": case, "design": "Deterministic template on shared-reference-slice TS facts",
              "slices": rows}
    write_json(out, output)
    return output


def main():
    cases = json.loads(MANIFEST.read_text())["cases"]
    for case in cases:
        build_template(case)
    refs = {case: expand_levels(reference_levels_cached(case)) for case in cases}
    preds = {arm: {case: expand_levels(prediction_levels(case, arm)) for case in cases}
             for arm in ARMS}
    result, per_case = evaluate_scope(refs, preds, cases, None, ARMS)
    result["paired_shared_llm_minus"] = {}
    for other in (TEMPLATE_ARM, "e5", "volume", "template"):
        result["paired_shared_llm_minus"][other] = paired_differences(
            per_case[LLM_ARM], per_case[other], cases)
        result["paired_shared_llm_minus"][other]["all_claim_precision"] = \
            all_claim_paired(per_case[LLM_ARM], per_case[other], cases)
    frozen = json.loads((ROOT / "anchor_reconciled_results.json").read_text())
    for arm in ("volume", "e5", "template"):
        assert np.isclose(result["arms"][arm]["micro"]["relation_f1"],
                          frozen["scopes"]["all_33"]["arms"][arm]["micro"]["relation_f1"])
    output = {"experiment": "Shared-reference-slice LLM versus matched deterministic template",
              "no_api_calls": True, "no_gpu": True, "n_patients": 50,
              "n_physical_rows": 244, "arms": result["arms"],
              "paired_shared_llm_minus": result["paired_shared_llm_minus"],
              "per_patient_counts": per_case}
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"arms": {arm: result["arms"][arm]["micro"] for arm in ARMS},
                      "paired": result["paired_shared_llm_minus"]},
                     ensure_ascii=False, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
