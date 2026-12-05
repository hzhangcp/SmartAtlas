"""表1/Fig3 的本体修正只读重评估；不改写任何逐点原始缓存。"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from smartatlas.atlas_pipeline import _derive_main_bronchi, radgenome_paths
from smartatlas.evaluate import eval_b1_slice, resolve_name, summarize_b1
from tools.a_ontology_reevaluate import legacy_resolve
from tools.reeval_b1 import load_needed_masks
from tools.reeval_b1_rescale import rescale_structures
from tools.stats_tests import wilson

ARMS = [
    ("volume_gpt4omini", "gpt-4o-mini", "B1", False),
    ("volume_gpt4o", "gpt-4o", "B1", False),
    ("video_gpt4omini", "gpt-4o-mini", "B1V", False),
    ("radiological_gpt4omini", "gpt-4o-mini-rot", "B1R", True),
    ("radiological_qwen235b", "qwen3-vl-235b", "B1R", True),
    ("radiological_qwen8b", "qwen3-vl-8b", "B1R", True),
    ("radiological_gemini", "gemini-pro", "B1R", True),
    ("radiological_gpt5", "gpt-5", "B1R", True),
]
OUT = Path("results/a_b1_ontology.json")


def needed(data):
    return {key for sl in data["slices"]
            for st in sl["llm"]["result"]["structures"]
            for key in resolve_name(st["name"])}


def masks_for(case, data, rotate):
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    required = needed(data)
    loaded = set(required)
    if "main_bronchus_left" in required or "main_bronchus_right" in required:
        loaded.update(("trachea", "bronchi"))
    masks = load_needed_masks(mask_dir, loaded)
    if "main_bronchus_left" in required or "main_bronchus_right" in required:
        raw = mask_dir / "bronchie.nii.gz" if isinstance(mask_dir, Path) else Path(mask_dir) / "bronchie.nii.gz"
        if raw.exists():
            masks["bronchie"] = nib.load(raw).get_fdata() > 0.5
            _derive_main_bronchi(masks, nib.load(vol).affine)
            masks.pop("bronchie", None)
    masks = {k: v for k, v in masks.items() if k in required}
    if rotate:
        masks = {n: np.fliplr(np.rot90(m, 1)) for n, m in masks.items()}
    return masks


def evaluate_arm(name, directory, suffix, rotate):
    rows_raw, rows_rescaled = [], []
    cdf = []
    files = sorted(Path("data/mvp_batch", directory).glob(f"valid_*_{suffix}.json"))
    diagnostic = name in ("radiological_qwen235b", "radiological_qwen8b", "radiological_gemini")
    for path in files:
        case = path.name.removesuffix(f"_{suffix}.json")
        data = json.loads(path.read_text())
        needs_recompute = diagnostic or any(
            index >= len(item.get("b1_eval", []))
            or legacy_resolve(structure["name"]) != resolve_name(structure["name"])
            for item in data["slices"]
            for index, structure in enumerate(item["llm"]["result"]["structures"]))
        masks = masks_for(case, data, rotate) if needs_recompute else {}
        for item in data["slices"]:
            z = int(item["slice"])
            mask_slices = {n: m[:, :, z] for n, m in masks.items()}
            if not mask_slices and needs_recompute:
                continue
            structures = item["llm"]["result"]["structures"]
            cached = item.get("b1_eval", [])
            evaluated = []
            for index, structure in enumerate(structures):
                old = cached[index] if index < len(cached) else None
                if old is not None and legacy_resolve(structure["name"]) == resolve_name(structure["name"]):
                    evaluated.append(old)
                else:
                    evaluated.extend(eval_b1_slice([structure], mask_slices))
            rows_raw.append(evaluated)
            if diagnostic:
                h = next(iter(mask_slices.values())).shape[0]
                w = next(iter(mask_slices.values())).shape[1]
                rows_rescaled.append(eval_b1_slice(
                    rescale_structures(structures, w, h), mask_slices))
            if name in ("volume_gpt4omini", "volume_gpt4o"):
                for row in evaluated:
                    if not row.get("matched"):
                        continue
                    drift = row.get("drift_voxels")
                    out = not row.get("point_in_mask") and (drift is None or np.isinf(drift))
                    if not out:
                        cdf.append(0.0 if row.get("point_in_mask") else float(drift))
    summary = summarize_b1(rows_raw)
    hits = sum(1 for rows in rows_raw for row in rows
               if row.get("matched") and row.get("point_in_mask"))
    drift_n = summary["n_annotations"] - hits
    summary["drift_wilson_ci95"] = list(wilson(drift_n, summary["n_annotations"]))
    summary["n_emitted_points"] = summary["n_annotations"] + summary["n_unresolved_names"]
    summary["n_cases"] = len(files)
    output = {"protocol": summary}
    if diagnostic:
        output["convention_corrected"] = summarize_b1(rows_rescaled)
    if cdf:
        output["cdf_median_including_hits_excluding_out_of_image"] = float(np.median(cdf))
        output["n_cdf"] = len(cdf)
        output["cdf_values"] = cdf
    return output


def main():
    result = {"experiment": "Read-only ontology-corrected B1 reevaluation",
              "no_api_calls": True, "raw_caches_modified": False,
              "arms": {}}
    for config in ARMS:
        print("running", config[0], flush=True)
        result["arms"][config[0]] = evaluate_arm(*config)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
