"""A 修订：无 LLM 的确定性模板叙述臂（50 例、249 层，零 API）。

模板只转写参考几何事实和本层银标准可见结构，因此其参考一致性与覆盖率
为构造性 100%，不是独立解剖学准确性证据。不调用 LLM judge，也不据此声称
模板教学质量更高；该臂用于检验 LLM 对几何一致性是否必要。
"""
import json
from pathlib import Path

from tools.unified_20case_compare import rg_masks
from smartatlas.vocab import CANONICAL

REF = Path("data/mvp_batch/gpt-4o-mini-v3")
OUT_DIR = Path("data/mvp_batch/template-v3")
OUT = Path("results/a_template_baseline.json")


def pair_key(pair):
    return tuple(sorted(pair))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_cases = n_slices = n_pairs = 0
    for path in sorted(REF.glob("valid_*_B3.json")):
        data = json.loads(path.read_text())
        case = path.name.removesuffix("_B3.json")
        masks = rg_masks(case)
        out_slices = []
        for item in data["slices"]:
            names = sorted(n for n in CANONICAL
                           if masks.get(n) is not None
                           and masks[n][:, :, int(item["slice"])].any())
            facts = sorted({pair_key(p) for p in item["geometry_touching_pairs"]})
            adjacent = {n: [] for n in names}
            for a, b in facts:
                if a in adjacent and b in adjacent:
                    adjacent[a].append(b)
                    adjacent[b].append(a)
            structures = []
            for name in names:
                partners = sorted(adjacent[name])
                zh = CANONICAL[name]["zh"]
                spatial = ("与" + "、".join(CANONICAL[p]["zh"] for p in partners) + "相邻。"
                           if partners else "在本层参考事实清单中无毗邻接触关系。")
                structures.append({
                    "name": name, "adjacent_to": partners,
                    "spatial_note": spatial,
                    "teaching_note": f"请结合连续断层识别{zh}的位置、边界及其与邻近结构的关系。",
                })
            out_slices.append({
                "slice": item["slice"], "anchor": item["anchor"],
                "llm": {"meta": {"model": "deterministic-template-v1",
                                  "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
                        "result": {"structures": structures,
                                   "slice_summary": f"本层共显示{len(names)}个参考结构。"}},
                "geometry_touching_pairs": [list(p) for p in facts],
                "template_verification": {
                    "kind": "constructive_identity_to_reference_fact_list",
                    "all_claimed_pairs_in_reference": True,
                },
            })
            n_slices += 1
            n_pairs += len(facts)
        (OUT_DIR / f"{case}_B3.json").write_text(json.dumps(
            {"case": case, "slices": out_slices}, ensure_ascii=False, indent=1) + "\n")
        n_cases += 1
    result = {
        "experiment": "A deterministic no-LLM template narrator",
        "date": "2026-11-17", "n_cases": n_cases, "n_slices": n_slices,
        "n_unique_reference_pairs": n_pairs, "api_calls": 0,
        "reference_structure_coverage": 1.0,
        "reference_relation_coverage": 1.0,
        "reference_fact_list_adjacency_precision": 1.0,
        "verification": "constructive identity to the silver-derived reference facts; "
                        "not independent anatomical accuracy",
        "teaching_quality": "not evaluated; no LLM judge used and no human benefit claimed",
        "outputs": str(OUT_DIR),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
