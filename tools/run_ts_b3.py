"""TS 掩码版 B3 端到端：真实分割误差下的系统表现（非银标准掩码）。

与 v3 的区别仅在于定位来源：掩码用 TotalSegmentator 推理输出
（data/ts_infer/<case>/），而非 RadGenome 银标准。毗邻事实由 TS 掩码
几何给出；LLM 声称的毗邻对分别在两套掩码上做 3D 接触核验：
  - precision_ts:     vs TS 掩码（自洽性）
  - precision_silver: vs RadGenome 掩码（分割噪声下的真实精确率，主指标）

用法：PYTHONPATH=. .venv/bin/python tools/run_ts_b3.py <n_cases> [n_workers] [model]
输出：data/mvp_batch/<model>-tsmask/<case>_B3.json + _eval_summary.json
"""

import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.evaluate import eval_b3_adjacency
from smartatlas.llm import AtlasLLM
from smartatlas.slice_render import (nearest_neighbors, render_slice,
                                     slice_touching_pairs, structure_positions)

BASE = "data/RadGenome/dataset"
TS_DIR = "data/ts_infer"
OUT_ROOT = "data/mvp_batch"


def run_one_case(volume_name: str, model: str, out_dir: str) -> dict:
    out_path = os.path.join(out_dir, f"{volume_name}_B3.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)

    fixed_vol = os.path.join(TS_DIR, "_fixed_input", f"{volume_name}.nii.gz")
    ct, masks_ts, affine = load_case(fixed_vol, os.path.join(TS_DIR, volume_name), "ts")
    rg_vol, rg_mask_dir = radgenome_paths(BASE, volume_name)
    _, masks_rg, _ = load_case(rg_vol, rg_mask_dir, "rg")

    slices = select_key_slices(masks_ts, affine)
    llm = AtlasLLM(model=model)

    slice_results = []
    for s in slices:
        z = s["slice"]
        mask_slices = {n: m[:, :, z] for n, m in masks_ts.items()}
        present = {n: p for n, p in structure_positions(mask_slices).items()
                   if p.get("present")}
        rgb = render_slice(ct[:, :, z], mask_slices, "lung", True)
        located = [{"name": n, "centroid_px": p["centroid_px"]}
                   for n, p in present.items()]
        touching = slice_touching_pairs(mask_slices)
        nearest = nearest_neighbors(mask_slices)
        llm_out = llm.narrate_atlas(rgb, located, touching, nearest)
        slice_results.append({
            "slice": z, "anchor": s["anchor"], "llm": llm_out,
            "geometry_touching_pairs": touching,
            "geometry_nearest": nearest,
            "adjacency_eval_ts": eval_b3_adjacency(
                llm_out["result"]["structures"], masks_ts),
            "adjacency_eval_silver": eval_b3_adjacency(
                llm_out["result"]["structures"], masks_rg),
        })

    result = {"case": volume_name, "slices": slice_results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def aggregate(case_results: list[dict]) -> dict:
    rows_ts, rows_sv, n_names = [], [], 0
    for cr in case_results:
        for sl in cr["slices"]:
            rows_ts.extend(sl["adjacency_eval_ts"])
            rows_sv.extend(sl["adjacency_eval_silver"])
            n_names += len(sl["llm"]["result"]["structures"])

    def precision(rows):
        if not rows:
            return {"n_claimed_pairs": 0}
        t = sum(1 for r in rows if r["touching_3d"])
        return {"n_claimed_pairs": len(rows),
                "geometric_precision": round(t / len(rows), 4)}

    return {"B3_adjacency_ts_masks": precision(rows_ts),
            "B3_adjacency_silver": precision(rows_sv),
            "B3_n_structures_narrated": n_names}


def main():
    n_cases = int(sys.argv[1])
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    model = sys.argv[3] if len(sys.argv) > 3 else "gpt-4o-mini"

    out_dir = os.path.join(OUT_ROOT, model + "-tsmask")
    os.makedirs(out_dir, exist_ok=True)

    with open("data/radgenome_valid_manifest.json") as f:
        matched = json.load(f)["matched"]
    cases = [c for c in matched[:n_cases]
             if os.path.exists(os.path.join(TS_DIR, c, "trachea.nii.gz"))
             and os.path.exists(os.path.join(TS_DIR, "_fixed_input", f"{c}.nii.gz"))]
    print(f"{len(cases)} cases with TS masks ready")

    results, failures = [], 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_one_case, c, model, out_dir): c for c in cases}
        for i, fut in enumerate(futures):
            c = futures[fut]
            try:
                results.append(fut.result())
            except Exception:
                failures += 1
                print(f"[FAIL] {c}\n{traceback.format_exc()}")
            if (i + 1) % 10 == 0:
                print(f"progress {i + 1}/{len(cases)} (fail={failures})")

    summary = aggregate(results)
    summary["n_cases_ok"] = len(results)
    summary["n_cases_fail"] = failures
    summary["model"] = model
    with open(os.path.join(out_dir, "_eval_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
