"""Post-freeze geometry-fact ablation on shared reference slices.

Both arms receive the same CT, TS contours, structure names and centroids. The
ablated arm receives no touching pairs or nearest-neighbor facts and uses a
prompt that explicitly asks the LLM to infer displayed-slice contact from the
image. The full arm is the cached shared-reference-slice SmartAtlas output.
No segmentation rerun or GPU is used.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from smartatlas.atlas_pipeline import load_case
from smartatlas.llm import NARRATE_SCHEMA
from smartatlas.slice_render import render_slice, structure_positions
from tools.a_holdout_anchor_reconcile import evaluate_scope, expand_levels
from tools.a_holdout_coverage_analysis import paired_differences
from tools.a_independent_holdout import (
    MANIFEST, ROOT, VOLUME_MODEL, prediction_levels, retry, write_json,
)
from tools.a_holdout_reference_slice_arm import reference_levels_cached

FULL = "volume_reference_slice"
ABLATED = "volume_reference_slice_no_geometry"
E5 = "e5"
OUT = ROOT / "geometry_ablation_results.json"


def no_geometry_prompts(located: list[dict]) -> tuple[str, str]:
    system = ("你是一名影像解剖学教学专家，正在为住院医师制作患者特异性CT解剖图谱。"
              "图像上的彩色轮廓是分割模型标出的解剖结构。输入提供结构名称和中心像素坐标，"
              "但没有提供几何引擎的毗邻或最近邻事实。请根据当前轴位图像、轮廓和中心坐标"
              "推断空间关系，不得声称使用了未提供的几何事实。")
    user = ("该层面由分割模型定位的结构清单（名称 + 中心像素坐标）：\n"
            + json.dumps(located, ensure_ascii=False, indent=1)
            + "\n请对每个结构输出毗邻结构、方位描述与一句教学要点，并给出本层整体讲解。\n"
              "规则：adjacent_to 仅列当前轴位图像上边界相互接触或间距约1个像素以内的结构；"
              "明显分离的不要列。所列结构必须也出现在 structures 的 name 中，"
              "无符合定义的关系则留空数组。spatial_note 描述相对方位；"
              "teaching_note 一句话指出辨认要领或临床意义。")
    return system, user


def run_case(case: str) -> dict:
    from smartatlas.llm import AtlasLLM

    out = ROOT / ABLATED / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    reference = json.loads((ROOT / "reference" / f"{case}.json").read_text())
    fixed = ROOT / "fixed_input" / f"{case}.nii.gz"
    ct, masks, _ = load_case(str(fixed), str(ROOT / "ts_infer" / case), "ts")
    llm = AtlasLLM(model=VOLUME_MODEL)
    rows = []
    for item in reference["slices"]:
        z = int(item["slice"])
        mask_slices = {name: mask[:, :, z] for name, mask in masks.items()}
        present = {name: p for name, p in structure_positions(mask_slices).items()
                   if p.get("present")}
        located = [{"name": name, "centroid_px": p["centroid_px"]}
                   for name, p in present.items()]
        rgb = render_slice(ct[:, :, z], mask_slices, "lung", True)
        system, user = no_geometry_prompts(located)
        result = llm._call(system, user, rgb, NARRATE_SCHEMA)
        rows.append({"slice": z, "anchor": item["anchor"], "llm": result,
                     "input_structures": located})
    output = {"case": case, "model": VOLUME_MODEL,
              "design": "Shared reference slice and TS contours/names/centroids, no geometric adjacency or nearest-neighbor facts",
              "post_freeze_sensitivity": True, "slices": rows}
    write_json(out, output)
    return output


def generate(cases: list[str], workers: int) -> None:
    failures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(retry, run_case, case): case for case in cases}
        for index, future in enumerate(futures, 1):
            case = futures[future]
            try:
                output = future.result()
                print(f"[{index}/{len(cases)}] {case}: {len(output['slices'])} slices; failures={len(failures)}", flush=True)
            except Exception as exc:
                failures[case] = f"{type(exc).__name__}: {exc}"
                print(f"[FAIL] {case}: {failures[case]}", flush=True)
    write_json(ROOT / "_geometry_ablation_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} failed cases; rerun to resume")


def evaluate() -> dict:
    cases = json.loads(MANIFEST.read_text())["cases"]
    generated_rows = 0
    for case in cases:
        reference = json.loads((ROOT / "reference" / f"{case}.json").read_text())
        generated = json.loads((ROOT / ABLATED / f"{case}.json").read_text())
        expected = [(r["anchor"], int(r["slice"])) for r in reference["slices"]]
        observed = [(r["anchor"], int(r["slice"])) for r in generated["slices"]]
        assert observed == expected
        generated_rows += len(observed)
    assert generated_rows == 244
    refs = {case: expand_levels(reference_levels_cached(case)) for case in cases}
    arms = (FULL, ABLATED, E5)
    preds = {arm: {case: expand_levels(prediction_levels(case, arm)) for case in cases}
             for arm in arms}
    result, per_case = evaluate_scope(refs, preds, cases, None, arms)
    paired = {
        "full_minus_ablated": paired_differences(per_case[FULL], per_case[ABLATED], cases),
        "ablated_minus_e5": paired_differences(per_case[ABLATED], per_case[E5], cases),
        "full_minus_e5": paired_differences(per_case[FULL], per_case[E5], cases),
    }
    output = {"experiment": "Post-freeze shared-reference-slice geometry-fact ablation",
              "generation_model": "gpt-4o-mini-2024-07-18", "generation_date": "2026-12-05",
              "no_gpu": True, "n_patients": 50, "n_physical_rows": generated_rows,
              "arms": result["arms"], "paired": paired,
              "per_patient_counts": per_case}
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"arms": {arm: result["arms"][arm]["micro"] for arm in arms},
                      "ci95": {arm: result["arms"][arm]["micro_ci95"] for arm in arms},
                      "paired": paired}, ensure_ascii=False, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("generate", "evaluate", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cases = json.loads(MANIFEST.read_text())["cases"]
    if args.phase in ("generate", "all"):
        generate(cases[:args.limit] if args.limit else cases, args.workers)
    if args.phase in ("evaluate", "all"):
        evaluate()


if __name__ == "__main__":
    main()
