"""运行成本表（论文表 #8）：从 mvp_batch 缓存的 llm/judge meta.usage 汇总。

价格（OpenAI 官方牌价，2026-09-04 核验，见 modelpricing.ai/openai）：
  gpt-4o-mini      input $0.15 / 1M, output $0.60 / 1M（缓存命中 input $0.075）
  gpt-4o           input $2.50 / 1M, output $10.00 / 1M（缓存命中 input $1.25）
计费口径：prompt_tokens 含 cached_tokens；缓存命中部分按缓存价计，
其余按全价 input 计。缓存中 5864 次调用仅 1 次 cached_tokens>0，影响可忽略。
耗时：缓存无任何时间戳/耗时字段，无法统计。
用法：PYTHONPATH=. .venv/bin/python tools/cost_report.py
输出：results/cost_per_case.json + 打印汇总
"""

import glob
import json
import os
from collections import defaultdict

PRICE = {  # $ per 1M tokens: (input, cached_input, output)
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
}
PRICE_DATE = "2026-09-04 (modelpricing.ai, official OpenAI price list)"

STAGE_BY_SUFFIX = {"_B1.json": "B1", "_B1R.json": "B1R", "_B1V.json": "B1V",
                   "_B3.json": "B3"}


def model_family(model: str) -> str:
    return "gpt-4o" if model.startswith("gpt-4o-") and "mini" not in model else model.split("-2024")[0]


def cost(model: str, prompt: int, cached: int, completion: int) -> float:
    pi, pc, po = PRICE[model_family(model)]
    return ((prompt - cached) * pi + cached * pc + completion * po) / 1e6


def collect():
    """逐例（case × 组 × 阶段）聚合 token 用量。"""
    per_case = defaultdict(lambda: {"prompt_tokens": 0, "completion_tokens": 0,
                                    "cached_tokens": 0, "n_calls": 0,
                                    "model": None, "cost_usd": 0.0})

    def add(key, meta):
        u = meta.get("usage") or {}
        model = meta.get("model", "?")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        r = per_case[key]
        r["model"] = model
        r["prompt_tokens"] += u.get("prompt_tokens", 0)
        r["completion_tokens"] += u.get("completion_tokens", 0)
        r["cached_tokens"] += cached
        r["n_calls"] += 1
        r["cost_usd"] += cost(model, u.get("prompt_tokens", 0), cached,
                              u.get("completion_tokens", 0))

    for group_dir in sorted(glob.glob("data/mvp_batch/*/")):
        group = os.path.basename(group_dir.rstrip("/"))
        for fp in sorted(glob.glob(os.path.join(group_dir, "*.json"))):
            b = os.path.basename(fp)
            if b.startswith("_"):
                continue
            stage = next((v for k, v in STAGE_BY_SUFFIX.items() if b.endswith(k)), None)
            if stage is None:
                continue
            case = b.rsplit("_", 1)[0].replace("valid_", "")
            for sl in json.load(open(fp)).get("slices", []):
                if sl.get("llm", {}).get("meta"):
                    add((group, stage, case), sl["llm"]["meta"])
        for judge_dir, jmodel_hint in (("judge", None), ("judge-gpt-4o", None)):
            for fp in sorted(glob.glob(os.path.join(group_dir, judge_dir, "*_judge.json"))):
                case = os.path.basename(fp).replace("_judge.json", "").replace("valid_", "")
                stage = "judge" if judge_dir == "judge" else "judge-gpt-4o"
                for sl in json.load(open(fp)).get("slices", []):
                    if sl.get("judge", {}).get("meta"):
                        add((group, stage, case), sl["judge"]["meta"])
    return per_case


def main():
    per_case = collect()
    records = [{"group": g, "stage": s, "case": c, **v}
               for (g, s, c), v in sorted(per_case.items())]

    # 汇总：stage × model_family
    agg = defaultdict(list)
    for r in records:
        agg[(r["stage"], model_family(r["model"]))].append(r)

    summary = {}
    print(f"{'stage':<14}{'model':<13}{'cases':>6}{'calls':>7}"
          f"{'avg_in':>9}{'avg_out':>9}{'avg_cost$':>11}{'total$':>9}")
    for (stage, fam), rs in sorted(agg.items()):
        n = len(rs)
        row = {
            "n_cases": n,
            "n_calls": sum(r["n_calls"] for r in rs),
            "avg_prompt_tokens_per_case": round(sum(r["prompt_tokens"] for r in rs) / n, 1),
            "avg_completion_tokens_per_case": round(sum(r["completion_tokens"] for r in rs) / n, 1),
            "avg_cached_tokens_per_case": round(sum(r["cached_tokens"] for r in rs) / n, 1),
            "avg_cost_usd_per_case": round(sum(r["cost_usd"] for r in rs) / n, 6),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rs), 4),
        }
        summary[f"{stage}|{fam}"] = row
        print(f"{stage:<14}{fam:<13}{n:>6}{row['n_calls']:>7}"
              f"{row['avg_prompt_tokens_per_case']:>9.0f}"
              f"{row['avg_completion_tokens_per_case']:>9.0f}"
              f"{row['avg_cost_usd_per_case']:>11.5f}{row['total_cost_usd']:>9.3f}")
    grand = sum(r["cost_usd"] for r in records)
    print(f"grand total: ${grand:.2f} over {len(records)} case-stage rows, "
          f"{sum(r['n_calls'] for r in records)} API calls")

    os.makedirs("results", exist_ok=True)
    out = {
        "pricing": {
            "date_verified": PRICE_DATE,
            "usd_per_1M_tokens": {
                "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
                "gpt-4o": {"input": 2.50, "cached_input": 1.25, "output": 10.00},
            },
            "billing_note": "prompt_tokens 含 cached_tokens；缓存命中按缓存价，其余全价。"
                            "全部 5864 次调用中仅 1 次 cached_tokens>0，影响可忽略。",
            "timing_note": "缓存无时间戳/耗时字段，无法统计每例耗时。",
        },
        "summary_by_stage_model": summary,
        "per_case": records,
    }
    with open("results/cost_per_case.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("results/cost_per_case.json saved")


if __name__ == "__main__":
    main()
