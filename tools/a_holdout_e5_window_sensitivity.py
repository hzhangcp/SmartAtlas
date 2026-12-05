"""论文 A：独立测试集 E5 的严格毗邻定义与双窗敏感性基线。

这是冻结主实验之后注册的敏感性分析，不替换原 E5 主结果。两组使用相同
Gemini、参考层面、温度与 schema：strict_lung 仅改变毗邻定义，strict_dual
同时加入同层纵隔窗。输出可断点续跑，评估完全复用固定参考口径。
"""
from __future__ import annotations

import argparse
import io
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.llm import NARRATE_SCHEMA, GeminiLLM, _extract_first_json
from smartatlas.slice_render import render_slice
from tools.a_holdout_coverage_analysis import (
    METRICS, bootstrap_ci, paired_differences,
)
from tools.a_independent_holdout import (
    E5_MODEL, MANIFEST, ROOT, counts, metrics, prediction_levels,
    reference_levels, write_json,
)

ARMS = ("strict_lung", "strict_dual")


def strict_prompts(dual: bool) -> tuple[str, str]:
    system = ("你是一名影像解剖学教学专家，正在为住院医师制作患者特异性"
              "CT 解剖图谱。请完全基于图像内容识别关键解剖结构并生成图谱叙述。"
              "图像为标准阅片位：图像左侧为患者右侧，图像右侧为患者左侧。")
    if dual:
        system += "输入由左右两个并排面板组成：左面板为肺窗，右面板为同一轴位层面的纵隔窗。"
    user = ("严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
            '{"structures": [{"name": "标准解剖名称", '
            '"adjacent_to": ["毗邻结构名", ...], '
            '"spatial_note": "相对方位描述", '
            '"teaching_note": "面向住院医师的一句话教学要点"}, ...], '
            '"slice_summary": "该层面的整体教学讲解"}\n'
            "规则：name 用规范解剖名称。本研究将 adjacent_to 操作化为："
            "仅列在当前轴位图像上边界相互接触，或边界间距约1个像素（约1 mm）"
            "以内的结构；明显分离且超过约1 mm 的不要列，不得用一般语义上的"
            "‘邻近’扩充清单。所列结构必须也出现在 structures 的 name 中，"
            "无符合定义的关系则留空数组。spatial_note 描述相对方位；"
            "teaching_note 一句话指出辨认要领或临床意义。")
    return system, user


def strict_narrate(llm: GeminiLLM, rgb: np.ndarray, dual: bool) -> dict:
    from google.genai import types
    from PIL import Image

    system, user = strict_prompts(dual)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    configs = [
        types.GenerateContentConfig(
            system_instruction=system, temperature=0,
            response_mime_type="application/json",
            response_json_schema=NARRATE_SCHEMA["schema"]),
        types.GenerateContentConfig(
            system_instruction=system, temperature=0,
            response_mime_type="application/json"),
        types.GenerateContentConfig(
            system_instruction=system, temperature=0),
    ]
    last_err = None
    for attempt in range(3):
        try:
            resp = llm.client.models.generate_content(
                model=llm.model,
                contents=[user, types.Part.from_bytes(
                    data=buf.getvalue(), mime_type="image/png")],
                config=configs[attempt],
            )
            usage = resp.usage_metadata
            try:
                result = json.loads(resp.text)
            except Exception:
                result = _extract_first_json(resp.text)
            return {
                "meta": {"model": llm.model,
                         "usage": {
                             "prompt_tokens": getattr(usage, "prompt_token_count", None),
                             "completion_tokens": getattr(usage, "candidates_token_count", None),
                             "total_tokens": getattr(usage, "total_token_count", None),
                         } if usage else None,
                         "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                         "structured_output_mode": ["json_schema", "json_mime", "prompt_forced"][attempt],
                         "post_freeze_sensitivity": True},
                "result": result,
            }
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(min(10 * 2 ** attempt, 60))
    raise last_err


def run_case(case: str, arm: str) -> dict:
    out = ROOT / f"e5_{arm}" / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    ref = json.loads((ROOT / "reference" / f"{case}.json").read_text())
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    ct, _, _ = load_case(vol, mask_dir, "rg")
    llm = GeminiLLM(model=E5_MODEL)
    rows = []
    for item in ref["slices"]:
        z = int(item["slice"])
        lung = render_slice(ct[:, :, z], None, "lung", draw_contours=False,
                            rotate_radiological=True)
        if arm == "strict_dual":
            med = render_slice(ct[:, :, z], None, "mediastinum",
                               draw_contours=False, rotate_radiological=True)
            rgb = np.concatenate([lung, med], axis=1)
        else:
            rgb = lung
        result = strict_narrate(llm, rgb, arm == "strict_dual")
        rows.append({"slice": z, "anchor": item["anchor"], "llm": result})
    output = {"case": case, "model": E5_MODEL, "sensitivity_arm": arm,
              "post_freeze_sensitivity": True, "slices": rows}
    write_json(out, output)
    return output


def generate(cases: list[str], arms: list[str], workers: int) -> None:
    jobs = [(case, arm) for arm in arms for case in cases]
    failures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case, case, arm): (case, arm)
                   for case, arm in jobs}
        for i, future in enumerate(futures, 1):
            case, arm = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures[f"{arm}/{case}"] = f"{type(exc).__name__}: {exc}"
                print(f"[FAIL] {arm}/{case}\n{traceback.format_exc()}", flush=True)
            print(f"[{i}/{len(jobs)}] {arm}/{case}; failures={len(failures)}", flush=True)
    write_json(ROOT / "_e5_window_sensitivity_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} failed; rerun to resume")


def evaluate(cases: list[str]) -> dict:
    refs = {case: reference_levels(case) for case in cases}
    per_case = {}
    for arm in ARMS:
        per_case[arm] = {
            case: counts(refs[case], prediction_levels(case, f"e5_{arm}"))
            for case in cases
        }
    original = {
        case: counts(refs[case], prediction_levels(case, "e5"))
        for case in cases
    }
    result = {
        "experiment": "Post-freeze E5 strict-adjacency and dual-window sensitivity",
        "post_freeze_sensitivity": True,
        "not_primary_endpoint": True,
        "model": E5_MODEL,
        "n_patients": len(cases),
        "definition": "Contact or approximately one pixel/mm in the displayed axial slice; no generic proximity beyond that rule.",
        "strict_dual_input": "Side-by-side lung W1500/L-600 and mediastinum W400/L40 panels of the identical reference slice.",
        "arms": {},
        "paired": {},
    }
    for arm in ARMS:
        result["arms"][arm] = {
            "micro": metrics(list(per_case[arm].values())),
            "micro_ci95": {
                key: bootstrap_ci(per_case[arm], cases, key)
                for key in ("structure_recall", *METRICS)
            },
        }
        result["paired"][f"{arm}_minus_original_e5"] = paired_differences(
            per_case[arm], original, cases)
    result["paired"]["strict_dual_minus_strict_lung"] = paired_differences(
        per_case["strict_dual"], per_case["strict_lung"], cases)
    write_json(ROOT / "e5_window_sensitivity.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("generate", "evaluate", "all"), default="all")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cases = json.loads(MANIFEST.read_text())["cases"]
    arms = args.arms.split(",")
    assert set(arms) <= set(ARMS)
    if args.phase in ("generate", "all"):
        generate(cases, arms, args.workers)
    if args.phase in ("evaluate", "all"):
        evaluate(cases)


if __name__ == "__main__":
    main()
