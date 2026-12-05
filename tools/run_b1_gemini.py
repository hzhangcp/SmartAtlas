"""Gemini 旗舰对照组：与 Table 1 旋转对照组（gpt-4o-mini-rot, B1R 臂）/
Qwen3-VL 臂完全相同的 L1/B1R 协议跑 Google Gemini。

- 病例子集：data/mvp_batch/gpt-4o-mini-rot/ 下的 50 个病例（与 Table 1 同集，
  与 qwen3-vl-235b / qwen3-vl-8b 臂完全一致）
- 渲染管线：render_slice(..., "lung", 无轮廓, rotate_radiological=True)
- prompt/解析：identify_prompts + prompt 内强制 JSON + _extract_first_json
  （GeminiLLM，见 smartatlas/llm.py）
- 评估：预测点在旋转后坐标系，掩码做同样 fliplr(rot90) 变换（同 run_mvp_batch B1R）
- 输出：data/mvp_batch/<out_name>/<case>_B1R.json，格式与现有 B1R 缓存一致

用法：
    PYTHONPATH=. .venv/bin/python tools/run_b1_gemini.py [model] [out_name] [limit] [workers]
    默认: gemini-3.1-pro-preview gemini-pro 0(全部) 2
"""

import glob
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.evaluate import eval_b1_slice, summarize_b1
from smartatlas.llm import GeminiLLM
from smartatlas.slice_render import render_slice

BASE = "data/RadGenome/dataset"
OUT_ROOT = "data/mvp_batch"
REF_DIR = "data/mvp_batch/gpt-4o-mini-rot"  # Table 1 旋转对照组（病例子集来源）


def ref_cases() -> list[str]:
    """Table 1 旋转对照组的 50 个病例 ID。"""
    files = sorted(glob.glob(os.path.join(REF_DIR, "*_B1R.json")))
    return [os.path.basename(f).replace("_B1R.json", "") for f in files]


def run_one_case(volume_name: str, llm: GeminiLLM, out_dir: str) -> dict:
    out_path = os.path.join(out_dir, f"{volume_name}_B1R.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)
    vol_path, mask_dir = radgenome_paths(BASE, volume_name)
    ct, masks, affine = load_case(vol_path, mask_dir, "rg")
    slices = select_key_slices(masks, affine)

    slice_results = []
    for s in slices:
        z = s["slice"]
        ct_slice = ct[:, :, z]
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        # 与 gpt-4o-mini-rot / qwen3-vl 组（B1R 臂）一致的渲染
        rgb = render_slice(ct_slice, None, "lung", False, rotate_radiological=True)
        llm_out = llm.identify_structures(rgb)
        # 预测点在旋转后坐标系，评估掩码做同样变换保持一致（同 run_mvp_batch B1R）
        rot_masks = {n: np.fliplr(np.rot90(m, 1)) for n, m in mask_slices.items()}
        b1_eval = eval_b1_slice(llm_out["result"]["structures"], rot_masks)
        slice_results.append({"slice": z, "anchor": s["anchor"],
                              "llm": llm_out, "b1_eval": b1_eval})
    arm_result = {"slices": slice_results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(arm_result, f, ensure_ascii=False, indent=1)
    return arm_result


def aggregate(results: list[dict]) -> dict:
    rows = [sl["b1_eval"] for r in results for sl in r.get("slices", [])]
    return summarize_b1(rows)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.1-pro-preview"
    out_name = sys.argv[2] if len(sys.argv) > 2 else "gemini-pro"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n_workers = min(int(sys.argv[4]) if len(sys.argv) > 4 else 2, 4)

    out_dir = os.path.join(OUT_ROOT, out_name)
    os.makedirs(out_dir, exist_ok=True)

    cases = ref_cases()
    if limit:
        cases = cases[:limit]
    print(f"model={model} out={out_dir} cases={len(cases)} workers={n_workers}")

    llm = GeminiLLM(model=model)
    results, failures = [], 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_one_case, c, llm, out_dir): c for c in cases}
        for i, fut in enumerate(futures):
            c = futures[fut]
            try:
                results.append(fut.result())
            except Exception:
                failures += 1
                print(f"[FAIL] {c}\n{traceback.format_exc()}")
            if (i + 1) % 10 == 0:
                print(f"progress {i + 1}/{len(cases)} (fail={failures})")

    summary = {"B1_localization": aggregate(results),
               "n_cases_ok": len(results), "n_cases_fail": failures,
               "model": model, "arms": ["B1R"]}
    with open(os.path.join(out_dir, "_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
