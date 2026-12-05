"""A：接在真实 TS 推理掩膜/几何事实后的无 LLM 模板臂。

50例均生成实际模板输出；统一20例用 RadGenome 银标准重新做2D/3D核验，
并按患者目录聚类。模板与 LLM 使用同一 tsmask 切面、掩膜和事实清单。
零 API，不覆盖银标准模板臂。
"""
import json
from pathlib import Path

from smartatlas.evaluate import eval_b3_adjacency
from smartatlas.vocab import CANONICAL
from tools.unified_20case_compare import CASE_DIR, rg_masks, touching_2d
from tools.a_patient_cluster_stats import patient_map, summarize

REF = Path("data/mvp_batch/gpt-4o-mini-tsmask")
OUT_DIR = Path("data/mvp_batch/template-tsmask")
OUT = Path("results/a_template_ts_backend.json")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases20 = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    per_case = {}
    n_slices = n_pairs = 0
    for path in sorted(REF.glob("valid_*_B3.json")):
        case = path.name.removesuffix("_B3.json")
        data = json.loads(path.read_text())
        masks = rg_masks(case) if case in cases20 else None
        out_slices = []
        for item in data["slices"]:
            facts = sorted({tuple(sorted(p)) for p in item["geometry_touching_pairs"]})
            names = set(item.get("geometry_nearest", {}))
            names.update(n for p in facts for n in p)
            adjacent = {n: [] for n in sorted(names)}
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
            out = {"slice": item["slice"], "anchor": item["anchor"],
                   "llm": {"meta": {"model": "deterministic-template-ts-v1",
                                     "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
                           "result": {"structures": structures,
                                      "slice_summary": f"本层 TS 推理事实覆盖{len(names)}个结构。"}},
                   "geometry_touching_pairs": [list(p) for p in facts]}
            if masks is not None:
                eval3d = eval_b3_adjacency(structures, masks)
                for row in eval3d:
                    row["touching_2d"] = touching_2d(masks, *row["pair"], int(item["slice"]))
                out["adjacency_eval_silver"] = eval3d
            out_slices.append(out)
            n_slices += 1
            n_pairs += len(facts)
        (OUT_DIR / f"{case}_B3.json").write_text(json.dumps(
            {"case": case, "slices": out_slices}, ensure_ascii=False, indent=1) + "\n")
        if case in cases20:
            rows3d, rows2d = [], []
            for item in out_slices:
                for row in item["adjacency_eval_silver"]:
                    rows3d.append(bool(row["touching_3d"]))
                    rows2d.append(row["touching_2d"])
            per_case[case] = {"rows3d": rows3d, "rows2d": rows2d,
                              "n_claimed": len(rows3d)}
    pmap = patient_map(cases20)
    result = {
        "experiment": "A deterministic template attached to actual TS inference facts",
        "date": "2026-11-18", "n_cases_generated": 50, "n_slices": n_slices,
        "n_unique_ts_fact_pairs": n_pairs, "api_calls": 0,
        "evaluation_cases": cases20, "evaluation_reference": "RadGenome silver masks",
        "2d": summarize(per_case, pmap, "2d"), "3d": summarize(per_case, pmap, "3d"),
        "outputs": str(OUT_DIR),
        "note": "Template and LLM share TS-derived slices/masks/facts; silver verification is independent of TS facts but not human gold standard.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
