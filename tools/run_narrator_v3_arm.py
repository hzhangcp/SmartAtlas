"""v3 强模型 narrator 臂：用与 gpt-4o-mini-v3 完全相同的病例集合、
输入事实与 prompt，只更换 narrator 模型，生成 data/mvp_batch/<model>-v3/。

病例集合取自参照目录（默认 data/mvp_batch/gpt-4o-mini-v3）里排序后的
全部 *_B3.json； pipeline 直接复用 tools/run_mvp_batch.run_one_case
（B3 臂），保证渲染、层面选择、几何事实与 prompt 逐字节一致。

成本保护：单例失败最多重试 2 次（共 3 次尝试），失败病例跳过并记录到
<out_dir>/_failures.json；已存在的缓存文件自动跳过（断点续跑）。

用法：PYTHONPATH=. .venv/bin/python tools/run_narrator_v3_arm.py [model] [n_workers]
输出：data/mvp_batch/<model>-v3/<case>_B3.json + _eval_summary.json + _failures.json
"""

import glob
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

from tools.run_mvp_batch import aggregate, run_one_case

REF_DIR = "data/mvp_batch/gpt-4o-mini-v3"
OUT_ROOT = "data/mvp_batch"
MAX_RETRIES = 2  # 首次失败后再重试 2 次


def run_with_retry(case: str, model: str, out_dir: str) -> dict:
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return run_one_case(case, model, ["B3"], out_dir)
        except Exception as e:
            last_exc = e
            print(f"[retry {attempt + 1}/{MAX_RETRIES + 1}] {case}: "
                  f"{type(e).__name__}: {e}")
    raise last_exc


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o"
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    cases = [os.path.basename(p).replace("_B3.json", "")
             for p in sorted(glob.glob(os.path.join(REF_DIR, "*_B3.json")))]
    out_dir = os.path.join(OUT_ROOT, model + "-v3")
    os.makedirs(out_dir, exist_ok=True)
    todo = [c for c in cases
            if not os.path.exists(os.path.join(out_dir, f"{c}_B3.json"))]
    print(f"{len(cases)} cases in reference set, {len(todo)} to run "
          f"(model={model}, out={out_dir})")

    results, failures = [], {}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_with_retry, c, model, out_dir): c
                   for c in todo}
        for i, fut in enumerate(futures):
            c = futures[fut]
            try:
                results.append(fut.result())
            except Exception:
                failures[c] = traceback.format_exc()
                print(f"[FAIL] {c}\n{failures[c]}")
            if (i + 1) % 10 == 0:
                print(f"progress {i + 1}/{len(todo)} (fail={len(failures)})")

    # 汇总时纳入全部已有缓存（含本轮之前跑出的）
    all_results = list(results)
    for c in cases:
        if c in {r["case"] for r in all_results} or c in failures:
            continue
        fp = os.path.join(out_dir, f"{c}_B3.json")
        if os.path.exists(fp):
            with open(fp) as f:
                all_results.append({"case": c, "arms": {"B3": json.load(f)}})

    summary = aggregate(all_results)
    summary["n_cases_ok"] = len(all_results)
    summary["n_cases_fail"] = len(failures)
    summary["model"] = model
    summary["arms"] = ["B3"]
    summary["reference_dir"] = REF_DIR
    with open(os.path.join(out_dir, "_eval_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "_failures.json"), "w",
              encoding="utf-8") as f:
        json.dump({"max_retries": MAX_RETRIES, "failures": failures},
                  f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
