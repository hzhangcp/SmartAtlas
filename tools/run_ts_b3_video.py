"""纯视频输入端到端 B3：视频重建容积 + 其 TS 掩码下的毗邻声称精确率。

与 run_ts_b3.py 的区别仅在于输入链路：
  - 容积：滚屏 MP4 逐帧堆叠的 8-bit 伪容积（data/ts_video_recon/_recon_<case>.nii.gz）
  - 定位掩码：对伪容积做 TS 推理的输出（data/ts_video_recon/<case>/）
  - 银标准核验：RadGenome 掩码（与 run_ts_b3 相同）

指标（与容积版配对）：
  - precision_ts:     vs 视频重建 TS 掩码（自洽性）
  - precision_silver: vs RadGenome 掩码（分割噪声下的真实精确率，主指标）

用法：PYTHONPATH=. .venv/bin/python tools/run_ts_b3_video.py [n_workers] [model]
输出：data/mvp_batch/<model>-videomask/<case>_B3.json + _eval_summary.json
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
VR_DIR = "data/ts_video_recon"
OUT_ROOT = "data/mvp_batch"


def run_one_case(volume_name: str, model: str, out_dir: str) -> dict:
    out_path = os.path.join(out_dir, f"{volume_name}_B3.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)

    recon_vol = os.path.join(VR_DIR, f"_recon_{volume_name}.nii.gz")
    ct, masks_ts, affine = load_case(recon_vol, os.path.join(VR_DIR, volume_name), "ts")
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
        rgb = render_slice(ct[:, :, z], mask_slices, "video", True)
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
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4o-mini"

    out_dir = os.path.join(OUT_ROOT, model + "-videomask")
    os.makedirs(out_dir, exist_ok=True)

    cases = sorted(d for d in os.listdir(VR_DIR)
                   if os.path.isdir(os.path.join(VR_DIR, d))
                   and os.path.exists(os.path.join(VR_DIR, f"_recon_{d}.nii.gz")))
    print(f"{len(cases)} video-recon cases")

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
            if (i + 1) % 5 == 0:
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
