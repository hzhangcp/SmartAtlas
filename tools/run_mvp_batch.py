"""MVP 批量运行：N 例 RadGenome valid × B1/B3 两臂，含评估与汇总。

用法：
    PYTHONPATH=. .venv/bin/python tools/run_mvp_batch.py <n_cases> [n_workers] [model]

输出：
    data/mvp_batch/<case>_B1.json / <case>_B3.json   每例原始结果
    data/mvp_batch/_eval_summary.json                汇总指标
"""

import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.evaluate import eval_b1_slice, eval_b3_adjacency, summarize_b1
from smartatlas.llm import AtlasLLM
from smartatlas.slice_render import render_slice, structure_positions, slice_touching_pairs, nearest_neighbors

BASE = "data/RadGenome/dataset"
OUT_ROOT = "data/mvp_batch"


def run_one_case(volume_name: str, model: str, arms: list[str], out_dir: str,
                 llm=None) -> dict:
    vol_path, mask_dir = radgenome_paths(BASE, volume_name)
    ct, masks, affine = load_case(vol_path, mask_dir, "rg")
    slices = select_key_slices(masks, affine)
    if llm is None:
        llm = AtlasLLM(model=model)

    case_result = {"case": volume_name, "arms": {}}
    for arm in arms:
        out_path = os.path.join(out_dir, f"{volume_name}_{arm}.json")
        if os.path.exists(out_path):
            with open(out_path) as f:
                case_result["arms"][arm] = json.load(f)
            continue
        slice_results = []
        for s in slices:
            z = s["slice"]
            ct_slice = ct[:, :, z]
            mask_slices = {n: m[:, :, z] for n, m in masks.items()}
            present = {n: p for n, p in structure_positions(mask_slices).items()
                       if p.get("present")}
            if arm == "B3":
                rgb = render_slice(ct_slice, mask_slices, "lung", True)
                located = [{"name": n, "centroid_px": p["centroid_px"]}
                           for n, p in present.items()]
                touching = slice_touching_pairs(mask_slices)
                nearest = nearest_neighbors(mask_slices)
                llm_out = llm.narrate_atlas(rgb, located, touching, nearest)
                adjacency_eval = eval_b3_adjacency(
                    llm_out["result"]["structures"], masks)
                slice_results.append({
                    "slice": z, "anchor": s["anchor"], "llm": llm_out,
                    "geometry_touching_pairs": touching,
                    "geometry_nearest": nearest,
                    "adjacency_eval": adjacency_eval})
            else:
                if arm == "B1V":
                    # 视频输入臂：从 MP4 解码真实视频帧（frame z == slice z）
                    import cv2
                    video_path = os.path.join("data/videos", f"{volume_name}.mp4")
                    cap = cv2.VideoCapture(video_path)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, z)
                    ok, frame = cap.read()
                    cap.release()
                    if not ok:
                        raise RuntimeError(f"cannot read frame {z} from {video_path}")
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                elif arm == "B1R":
                    # 旋转到标准阅片位的对照臂（早期缓存为原始数组方向=侧卧位，
                    # 本臂排除"图像旋转导致漂移"这一混淆因素）
                    rgb = render_slice(ct_slice, None, "lung", False,
                                       rotate_radiological=True)
                    llm_out = llm.identify_structures(rgb)
                    # 预测点在旋转后坐标系，评估掩码做同样变换保持一致
                    rot_masks = {n: np.fliplr(np.rot90(m, 1))
                                 for n, m in mask_slices.items()}
                    b1_eval = eval_b1_slice(llm_out["result"]["structures"],
                                            rot_masks)
                    slice_results.append({
                        "slice": z, "anchor": s["anchor"], "llm": llm_out,
                        "b1_eval": b1_eval})
                    continue
                else:  # B1：从容积直接渲染（无压缩损失的对照）
                    rgb = render_slice(ct_slice, None, "lung", False)
                llm_out = llm.identify_structures(rgb)
                b1_eval = eval_b1_slice(llm_out["result"]["structures"], mask_slices)
                slice_results.append({
                    "slice": z, "anchor": s["anchor"], "llm": llm_out,
                    "b1_eval": b1_eval})
        arm_result = {"slices": slice_results}
        case_result["arms"][arm] = arm_result
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(arm_result, f, ensure_ascii=False, indent=1)
    return case_result


def aggregate(case_results: list[dict]) -> dict:
    b1_rows = []
    adj_rows = []
    b3_names = 0
    for cr in case_results:
        for arm_name, arm_data in cr["arms"].items():
            for sl in arm_data.get("slices", []):
                if "b1_eval" in sl:
                    b1_rows.append(sl["b1_eval"])
                if "adjacency_eval" in sl:
                    adj_rows.extend(sl["adjacency_eval"])
                    b3_names += len(sl["llm"]["result"]["structures"])
    summary = {"B1_localization": summarize_b1(b1_rows)}
    if adj_rows:
        touching = sum(1 for r in adj_rows if r["touching_3d"])
        summary["B3_adjacency"] = {
            "n_claimed_pairs": len(adj_rows),
            "geometric_precision": round(touching / len(adj_rows), 4),
        }
    summary["B3_n_structures_narrated"] = b3_names
    return summary


def main():
    n_cases = int(sys.argv[1])
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    model = sys.argv[3] if len(sys.argv) > 3 else "gpt-4o-mini"
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["B1", "B3"]
    dir_suffix = sys.argv[5] if len(sys.argv) > 5 else ""

    out_dir = os.path.join(OUT_ROOT, model + dir_suffix)
    os.makedirs(out_dir, exist_ok=True)

    with open("data/radgenome_valid_manifest.json") as f:
        matched = json.load(f)["matched"]
    cases = matched[:n_cases]

    results, failures = [], 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_one_case, c, model, arms, out_dir): c for c in cases}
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
    summary["arms"] = arms
    with open(os.path.join(out_dir, "_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
