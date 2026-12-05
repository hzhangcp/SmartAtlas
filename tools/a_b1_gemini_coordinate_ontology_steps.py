"""Separate Gemini coordinate conversion from ontology remapping on identical points.

All four evaluations use the same 2,805 emitted points and the same rotated
reference masks. Original name matching comes from each point's cached b1_eval;
revised matching uses the frozen canonical-key/alias resolver. Only coordinates
and candidate names vary. Exact hit counts are counted from rows, never inferred
from rounded percentages. No raw cache is modified and no API is called.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from smartatlas.evaluate import point_in_any_mask, resolve_name, summarize_b1
from tools.a_b1_ontology import masks_for
from tools.reeval_b1_rescale import rescale_structures

OUT = Path("results/a_b1_gemini_coordinate_ontology_steps.json")


def evaluate(structures, masks, candidate_lists):
    height = next(iter(masks.values())).shape[0]
    rows = []
    for structure, candidates in zip(structures, candidate_lists):
        name = structure["name"]
        x, y = int(round(structure["point"][0])), int(round(structure["point"][1]))
        if not candidates:
            rows.append({"name": name, "matched": False, "reason": "name_unresolved"})
            continue
        hit, drift, hit_name = point_in_any_mask(x, y, masks, candidates)
        hit_flip, drift_flip, _ = point_in_any_mask(x, height - 1 - y, masks, candidates)
        rows.append({"name": name, "matched": True, "candidates": candidates,
                     "point": [x, y], "point_in_mask": hit,
                     "drift_voxels": None if hit else round(drift, 1),
                     "nearest_structure": hit_name,
                     "point_in_mask_yflip": hit_flip,
                     "drift_voxels_yflip": None if hit_flip else round(drift_flip, 1)})
    return rows


def main():
    names = ("raw_coordinates_original_aliases", "rescaled_coordinates_original_aliases",
             "raw_coordinates_revised_ontology", "rescaled_coordinates_revised_ontology")
    stages = {name: [] for name in names}
    per_case = {name: defaultdict(list) for name in names}
    files = sorted(Path("data/mvp_batch/gemini-pro").glob("valid_*_B1R.json"))
    assert len(files) == 50
    emitted = 0
    for index, path in enumerate(files, 1):
        case = path.name.removesuffix("_B1R.json")
        data = json.loads(path.read_text())
        # Use the B1 loader, including geometrically derived main-bronchus masks.
        masks = masks_for(case, data, True)
        for item in data["slices"]:
            z = int(item["slice"])
            mask_slices = {name: mask[:, :, z] for name, mask in masks.items()}
            structures = item["llm"]["result"]["structures"]
            emitted += len(structures)
            height = next(iter(mask_slices.values())).shape[0]
            width = next(iter(mask_slices.values())).shape[1]
            rescaled = rescale_structures(structures, width, height)
            cached = item.get("b1_eval", [])
            original = [list(cached[i].get("candidates", []))
                        if i < len(cached) and cached[i].get("matched") else []
                        for i in range(len(structures))]
            revised = [resolve_name(structure["name"]) for structure in structures]
            evaluated = {
                "raw_coordinates_original_aliases": evaluate(structures, mask_slices, original),
                "rescaled_coordinates_original_aliases": evaluate(rescaled, mask_slices, original),
                "raw_coordinates_revised_ontology": evaluate(structures, mask_slices, revised),
                "rescaled_coordinates_revised_ontology": evaluate(rescaled, mask_slices, revised),
            }
            for name, rows in evaluated.items():
                stages[name].append(rows)
                per_case[name][case].append(rows)
        if index % 10 == 0:
            print(f"{index}/{len(files)} cases", flush=True)
    assert emitted == 2805
    result = {"experiment": "Gemini coordinate and ontology corrections on identical emitted points",
              "no_api_calls": True, "raw_caches_modified": False,
              "n_cases": len(files), "n_emitted_points": emitted, "arms": {},
              "per_case": {}}
    for name, rows in stages.items():
        summary = summarize_b1(rows)
        matched = sum(row.get("matched", False) for group in rows for row in group)
        hits = sum(bool(row.get("matched") and row.get("point_in_mask"))
                   for group in rows for row in group)
        assert matched == summary["n_annotations"]
        summary["n_hits"] = hits
        summary["name_match_coverage_all_emitted"] = matched / emitted
        summary["point_in_mask_rate_all_emitted"] = hits / emitted
        result["arms"][name] = summary
        result["per_case"][name] = {}
        for case, groups in per_case[name].items():
            result["per_case"][name][case] = {
                "n_matched": sum(row.get("matched", False) for group in groups for row in group),
                "n_hits": sum(bool(row.get("matched") and row.get("point_in_mask"))
                              for group in groups for row in group),
            }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({name: {k: v for k, v in result["arms"][name].items()
                             if k in ("n_annotations", "n_hits", "origin_top_left",
                                      "name_match_coverage_all_emitted",
                                      "point_in_mask_rate_all_emitted")}
                      for name in names}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
