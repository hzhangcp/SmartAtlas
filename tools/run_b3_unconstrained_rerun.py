"""R1（审计 2026-10-06）：无约束邻接臂补跑——65.7%（7,916 对）无逐对缓存的补救。

原臂定义（肺癌gpt项目/SmartAtlas_论文1_MVP结果汇总.md §2）：
同一批 50 例教学层切片，给 gpt-4o-mini 看层面图 + 结构清单，不提供几何
事实清单，模型自由判断哪些结构对毗邻；声称对用 eval_b3_adjacency
（RadGenome 银标准 3D 掩码，1 体素膨胀）核验。原结果 65.7% 无任何逐对
缓存（stats_tests.py:172-194 自述），本脚本补跑并落盘逐对缓存。

prompt 说明（如实）：原臂 prompt 文件未留存，无法确证原文。本脚本复用
smartatlas/llm.py 中 narrate_prompts(located, touching_pairs=None,
nearest=None) 的现存分支——这是仓库中唯一存留的"有结构清单、无几何事实
清单"的 B3 prompt 路径（与约束臂同一 system/user 模板，仅缺毗邻对与最近
邻两节事实）。输入图像与约束臂逐字节同一渲染（render_slice 肺窗 + 轮廓，
不旋转）。层号取自 data/mvp_batch/gpt-4o-mini-v3 缓存（50 例 × 249 层，
与其他臂可比）。

口径说明：eval_b3_adjacency 对无法解析为规范掩码名的结构名静默跳过
（与原臂一致，故"不可验证声称"不进入精度分母；本脚本额外逐层记录
n_claimed_adjacent 与 n_unverifiable 以便透明核对——原臂此数字不明）。

成本保护：gpt-4o-mini 定价按 $0.15/1M input、$0.60/1M output 计；
每次调用后打印累计台账，预计总成本 <$1；若累计成本超 $3 立即中止。
单例失败最多重试 2 次（共 3 次尝试）；已有缓存自动跳过（断点续跑）。

用法：PYTHONPATH=. .venv/bin/python tools/run_b3_unconstrained_rerun.py [n_workers] [--limit N]
输出：
  data/mvp_batch/gpt-4o-mini-unconstrained/<case>_B3.json  逐对缓存
  results/unconstrained_adjacency_rerun.json               汇总（与原 65.7% 对照）
"""

import glob
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.evaluate import eval_b3_adjacency
from smartatlas.llm import AtlasLLM
from smartatlas.slice_render import render_slice, structure_positions
from tools.stats_tests import wilson

BASE = "data/RadGenome/dataset"
REF_DIR = "data/mvp_batch/gpt-4o-mini-v3"
OUT_DIR = "data/mvp_batch/gpt-4o-mini-unconstrained"
RESULTS = "results/unconstrained_adjacency_rerun.json"
MAX_RETRIES = 2  # 首次失败后再重试 2 次（AtlasLLM._call 内部另有 4 次指数退避）
MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15e-6, 0.60e-6  # USD/token
COST_ABORT = 3.0  # USD，超过即中止

ORIG = {"precision": 0.657, "n_pairs": 7916}


class CostLedger:
    """线程安全的累计成本台账。"""

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def add(self, usage: dict):
        with self._lock:
            self.prompt_tokens += usage.get("prompt_tokens") or 0
            self.completion_tokens += usage.get("completion_tokens") or 0
            self.calls += 1
            cost = self.cost
        print(f"[cost] call {self.calls}: +{usage.get('prompt_tokens')}in/"
              f"+{usage.get('completion_tokens')}out, "
              f"cum={self.prompt_tokens}in/{self.completion_tokens}out "
              f"= ${cost:.4f}")
        if cost > COST_ABORT:
            raise RuntimeError(f"cost ${cost:.2f} exceeds abort threshold "
                               f"${COST_ABORT:.2f}; stopping")

    @property
    def cost(self):
        return self.prompt_tokens * PRICE_IN + self.completion_tokens * PRICE_OUT


def run_one_case(volume_name: str, llm: AtlasLLM, ledger: CostLedger) -> dict:
    out_path = os.path.join(OUT_DIR, f"{volume_name}_B3.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)

    with open(os.path.join(REF_DIR, f"{volume_name}_B3.json")) as f:
        ref = json.load(f)
    vol_path, mask_dir = radgenome_paths(BASE, volume_name)
    ct, masks, _ = load_case(vol_path, mask_dir, "rg")

    slice_results = []
    for s in ref["slices"]:
        z = s["slice"]
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        present = {n: p for n, p in structure_positions(mask_slices).items()
                   if p.get("present")}
        # 与约束臂同一渲染（肺窗 + 轮廓、不旋转），唯一差异 = 无几何事实
        rgb = render_slice(ct[:, :, z], mask_slices, "lung", True)
        located = [{"name": n, "centroid_px": p["centroid_px"]}
                   for n, p in present.items()]
        llm_out = llm.narrate_atlas(rgb, located, None, None)
        ledger.add(llm_out["meta"].get("usage") or {})
        structs = llm_out["result"].get("structures", [])
        known = set(masks.keys())
        n_claimed = sum(len(s2.get("adjacent_to", []) or []) for s2 in structs)
        n_unver = sum(1 for s2 in structs for dst in (s2.get("adjacent_to") or [])
                      if s2.get("name") not in known or dst not in known
                      or dst == s2.get("name"))
        adjacency_eval = eval_b3_adjacency(structs, masks)
        slice_results.append({
            "slice": z, "anchor": s["anchor"], "llm": llm_out,
            "n_claimed_adjacent": n_claimed,
            "n_unverifiable": n_unver,
            "adjacency_eval_silver": adjacency_eval,
        })
    result = {"case": volume_name, "arm": "B3_unconstrained_rerun",
              "prompt_note": "narrate_prompts(touching_pairs=None, nearest=None) "
                             "现存分支；原臂 prompt 未留存（见脚本头注释）",
              "reference_slices": REF_DIR,
              "slices": slice_results}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def run_with_retry(case: str, llm: AtlasLLM, ledger: CostLedger) -> dict:
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return run_one_case(case, llm, ledger)
        except Exception as e:
            last_exc = e
            print(f"[retry {attempt + 1}/{MAX_RETRIES + 1}] {case}: "
                  f"{type(e).__name__}: {e}")
            time.sleep(min(2 ** attempt * 10, 60))
    raise last_exc


def aggregate(files: list[str], ledger: CostLedger, failures: dict) -> dict:
    rows, by_case = [], {}
    n_slices = n_claimed = n_unver = 0
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        case = d["case"]
        for sl in d["slices"]:
            n_slices += 1
            n_claimed += sl.get("n_claimed_adjacent", 0)
            n_unver += sl.get("n_unverifiable", 0)
            for r in sl.get("adjacency_eval_silver", []):
                ok = bool(r["touching_3d"])
                rows.append(ok)
                by_case.setdefault(case, []).append(ok)
    k, n = sum(rows), len(rows)
    p = k / n if n else None
    per_case = {c: {"n": len(v), "k": int(sum(v)),
                    "precision": round(float(np.mean(v)), 4)}
                for c, v in sorted(by_case.items())}
    diff_pp = (p - ORIG["precision"]) * 100 if p is not None else None
    summary = {
        "experiment": "R1 无约束邻接臂补跑（审计 2026-10-06）",
        "model_id": MODEL,
        "date": time.strftime("%Y-%m-%d"),
        "n_cases": len(files),
        "n_cases_fail": len(failures),
        "n_slices": n_slices,
        "n_claimed_adjacent_raw": n_claimed,
        "n_unverifiable_skipped": n_unver,
        "unverifiable_note": "eval_b3_adjacency 对非规范名/自身对静默跳过，"
                             "不进分母（与原臂口径一致；原臂此数字不明）",
        "n_verified_pairs": n,
        "n_touching_3d": k,
        "adjacency_precision_micro": round(p, 4) if p is not None else None,
        "wilson_ci95": list(wilson(k, n)),
        "per_case_precision": per_case,
        "original_reported": {**ORIG,
                              "wilson_ci95_recomputed": list(
                                  wilson(round(ORIG["precision"] * ORIG["n_pairs"]),
                                         ORIG["n_pairs"])),
                              "note": "原臂无逐对缓存，仅聚合行"},
        "diff_vs_original_pp": round(diff_pp, 2) if diff_pp is not None else None,
        "diff_abs_gt_3pp": bool(abs(diff_pp) > 3) if diff_pp is not None else None,
        "slice_set": f"{REF_DIR} 缓存层号（50 例 × 249 层）",
        "verification": "eval_b3_adjacency：RadGenome 银标准 3D 掩码，1 体素膨胀",
        "prompt": "narrate_prompts(located, touching_pairs=None, nearest=None) "
                  "现存分支重建；原 prompt 未留存，无法逐字节确证",
        "cost_ledger": {"calls": ledger.calls,
                        "prompt_tokens": ledger.prompt_tokens,
                        "completion_tokens": ledger.completion_tokens,
                        "cost_usd_est": round(ledger.cost, 4),
                        "price_assumption": "gpt-4o-mini $0.15/1M in, $0.60/1M out"},
    }
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary


def main():
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    os.makedirs(OUT_DIR, exist_ok=True)
    cases = [os.path.basename(p).replace("_B3.json", "")
             for p in sorted(glob.glob(os.path.join(REF_DIR, "*_B3.json")))]
    if limit:
        cases = cases[:limit]
    print(f"{len(cases)} cases (ref={REF_DIR}, out={OUT_DIR}, workers={n_workers})")

    ledger = CostLedger()
    failures = {}
    todo = [c for c in cases
            if not os.path.exists(os.path.join(OUT_DIR, f"{c}_B3.json"))]
    print(f"{len(todo)} cases to generate")
    llm = AtlasLLM(model=MODEL)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_with_retry, c, llm, ledger): c for c in todo}
        for i, fut in enumerate(futures):
            c = futures[fut]
            try:
                fut.result()
            except Exception:
                failures[c] = traceback.format_exc()
                print(f"[FAIL] {c}\n{failures[c]}")
            if (i + 1) % 10 == 0:
                print(f"progress {i + 1}/{len(todo)} (fail={len(failures)}, "
                      f"cost=${ledger.cost:.4f})")
    with open(os.path.join(OUT_DIR, "_failures.json"), "w", encoding="utf-8") as f:
        json.dump({"max_retries": MAX_RETRIES, "failures": failures},
                  f, ensure_ascii=False, indent=1)

    files = sorted(glob.glob(os.path.join(OUT_DIR, "*_B3.json")))
    summary = aggregate(files, ledger, failures)
    slim = {k: v for k, v in summary.items() if k != "per_case_precision"}
    print(json.dumps(slim, ensure_ascii=False, indent=1))
    print(f"\nwritten -> {RESULTS}; total cost est ${ledger.cost:.4f}")


if __name__ == "__main__":
    main()
