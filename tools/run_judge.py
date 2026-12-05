"""对缓存的 B3 结果批量跑 LLM 裁判，输出评分分布。

用法：PYTHONPATH=. .venv/bin/python tools/run_judge.py <model_dir> [n_cases] [judge_model]
示例：PYTHONPATH=. .venv/bin/python tools/run_judge.py data/mvp_batch/gpt-4o-mini 50
"""

import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from smartatlas.judge import AtlasJudge


def judge_case(fp: str, judge: AtlasJudge, out_dir: str) -> dict | None:
    case = os.path.basename(fp).replace("_B3.json", "")
    out_path = os.path.join(out_dir, f"{case}_judge.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)
    with open(fp) as f:
        data = json.load(f)
    slice_scores = []
    for sl in data["slices"]:
        narration = sl["llm"]["result"]
        # 新版缓存有 geometry_touching_pairs（几何约束臂）；旧版无约束臂不评
        pairs = sl.get("geometry_touching_pairs")
        if pairs is None:
            return None
        # 事实侧以毗邻对为准（像素坐标未缓存，方位描述的正确性由抽样人评覆盖）
        score = judge.judge_slice(narration, [], pairs)
        slice_scores.append({"slice": sl["slice"], "judge": score})
    result = {"case": case, "slices": slice_scores}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def main():
    model_dir = sys.argv[1]
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    judge_model = sys.argv[3] if len(sys.argv) > 3 else "gpt-4o-mini"

    # 裁判模型进目录名，避免不同裁判的结果互相覆盖（默认模型保持旧路径兼容）
    out_dir = os.path.join(model_dir, "judge" if judge_model == "gpt-4o-mini"
                           else f"judge-{judge_model}")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(model_dir, "*_B3.json")))[:n_cases]
    judge = AtlasJudge(model=judge_model)

    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(lambda fp: judge_case(fp, judge, out_dir), files):
            if r:
                results.append(r)

    dims = ["accuracy", "completeness", "teaching_quality"]
    agg = {d: [] for d in dims}
    n_issues = 0
    for r in results:
        for sl in r["slices"]:
            s = sl["judge"]["result"]
            for d in dims:
                agg[d].append(s[d])
            n_issues += len(s["issues"])
    import numpy as np
    summary = {"judge_model": judge_model, "n_cases": len(results),
               "n_slices": sum(len(r["slices"]) for r in results),
               "n_issues": n_issues}
    for d in dims:
        v = agg[d]
        summary[d] = {"mean": round(float(np.mean(v)), 3),
                      "pct_ge4": round(float(np.mean([x >= 4 for x in v])), 4)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    with open(os.path.join(out_dir, "_judge_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
