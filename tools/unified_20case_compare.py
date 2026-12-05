"""统一口径 20 例四方邻接精度对比（全部从现有缓存重算，不调任何 API）。

背景：论文中四个"邻接精度"数字口径不一（90.2 = 体积通路 tsmask 50 例；
89.3 = 视频通路 videomask 20 例；60.8 = E5 50 例；72.2 = E6 20 例；
19.9 = E6 参考层 2D 补充口径）。本脚本在**同一批 20 个视频病例**
（data/ts_video_recon/ 的目录名）上，用一致口径重算四方对比。

输入（全部为已有缓存，只读）：
  1. 体积通路  data/mvp_batch/gpt-4o-mini-tsmask/<case>_B3.json   （50 例，限 20 例）
  2. 视频通路  data/mvp_batch/gpt-4o-mini-videomask/<case>_B3.json（20 例）
  3. E5        data/mvp_batch/gemini-e2e-unconstrained/<case>_B3.json（50 例，限 20 例；
               即 results/e5_e2e_unconstrained.json 的逐例缓存）
  4. E6        data/mvp_batch/gemini-video-e2e/<case>.json（20 例；
               即 results/e6_video_mllm.json 的逐例缓存）
  银标准掩码  data/RadGenome/dataset（经 smartatlas.atlas_pipeline.load_case
               的 rg 分支读取；identity affine，纯体素操作）

口径：
  - 3D 主口径：逐对核验结论直接取缓存（体积/视频通路 = adjacency_eval_silver，
    E5 = adjacency_eval，E6 = levels[].adjacency_eval），四者均为
    "RadGenome 银标准 3D 掩码 + 1 体素膨胀接触"，验证代码见
    smartatlas/evaluate.py eval_b3_adjacency 与
    tools/run_e5_e2e_unconstrained.py eval_e5_adjacency。
    micro 精度 = 全体声称对合并后 touching_3d 比例；Wilson 95% CI；
    每病例精度均值±SD。
  - 2D 展示层口径（补充）：体积/视频通路在声称所在切片 z 上做 2D 1 体素
    膨胀接触（银标准 mask 从盘读，仿 tools/run_e6_video_mllm.py eval_level_2d）；
    E5 用其 resolved 声称 + 缓存层号同样本地复算（候选组合按
    eval_e5_adjacency 规则确定性重建）；E6 直接取缓存的
    touching_2d_ref_slice（在银标准锚点参考层上；参考层任一侧 mask 为空
    的声称不可判定，剔出分母）。所有 2D 口径中"该层任一侧掩码为空 /
    层号越界"的声称记为不可判定，不计入分母。
  - 配对比较（3D 口径，20 例共有病例）：配对 micro 精度差 +
    病例簇配对 bootstrap 95% CI（seed=42, N_BOOT=10,000，两臂同步重抽样
    同一批病例）。逐对 McNemar 不适用：四方声称对集合不同（不同输入、
    选层、掩码与自由叙述），无法构造同一批声称的 2x2 表——只做病例级，
    并在输出中说明。

用法：PYTHONPATH=. .venv/bin/python tools/unified_20case_compare.py
输出：results/unified_20case_compare.json + stdout 关键数字与中间计数。
"""

import glob
import json
import os

import numpy as np
from scipy import ndimage

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.evaluate import resolve_name
from tools.stats_tests import wilson

SEED = 42
N_BOOT = 10_000
RG_BASE = "data/RadGenome/dataset"
CASE_DIR = "data/ts_video_recon"
DIR_TS = "data/mvp_batch/gpt-4o-mini-tsmask"
DIR_VID = "data/mvp_batch/gpt-4o-mini-videomask"
DIR_E5 = "data/mvp_batch/gemini-e2e-unconstrained"
DIR_E6 = "data/mvp_batch/gemini-video-e2e"
OUT = "results/unified_20case_compare.json"


# ---------------------------------------------------------------- 掩码

_MASK_CACHE: dict[str, dict] = {}


def rg_masks(case: str) -> dict[str, np.ndarray]:
    if case not in _MASK_CACHE:
        vol_path, mask_dir = radgenome_paths(RG_BASE, case)
        _, masks, _ = load_case(vol_path, mask_dir, "rg", load_volume=False)
        _MASK_CACHE[case] = masks
    return _MASK_CACHE[case]


def touching_2d(masks, a, b, z):
    """单层 2D 1 体素膨胀接触；任一侧该层为空或 z 越界 -> None（不可判定）。"""
    ma, mb = masks.get(a), masks.get(b)
    if ma is None or mb is None or not (0 <= z < ma.shape[2]):
        return None
    sa, sb = ma[:, :, z], mb[:, :, z]
    if not sa.any() or not sb.any():
        return None
    return bool((ndimage.binary_dilation(sa, iterations=1) & sb).any())


# ---------------------------------------------------------------- 逐臂收集

def collect_engine_arm(directory: str, cases: list[str]) -> dict:
    """体积/视频通路：3D 取缓存 adjacency_eval_silver；2D 在声称层本地复算。

    声称对为规范键单组合；声称总数从 llm.result.structures 的 adjacent_to
    累计（核验时 src/dst 不在银标准掩码集中的对被跳过 = 不可验证）。
    """
    per_case = {}
    for c in cases:
        with open(os.path.join(directory, f"{c}_B3.json")) as f:
            d = json.load(f)
        masks = rg_masks(c)
        rows3d, rows2d = [], []
        n_claimed = 0
        for s in d["slices"]:
            z = int(s["slice"])
            for st in s["llm"]["result"].get("structures", []):
                n_claimed += len(st.get("adjacent_to", []) or [])
            for r in s.get("adjacency_eval_silver", []):
                a, b = r["pair"]
                rows3d.append(bool(r["touching_3d"]))
                rows2d.append(touching_2d(masks, a, b, z))
        per_case[c] = {"rows3d": rows3d, "rows2d": rows2d,
                       "n_claimed": n_claimed}
    return per_case


def collect_e5(cases: list[str]) -> dict:
    """E5：3D 取缓存 adjacency_eval；2D 按 eval_e5_adjacency 规则重建候选
    组合后在缓存层号上本地复算（任一候选组合接触即 true，全部组合该层
    不可判定则 None）。"""
    per_case = {}
    for c in cases:
        fp = os.path.join(DIR_E5, f"{c}_B3.json")
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            d = json.load(f)
        masks = rg_masks(c)
        rows3d, rows2d = [], []
        n_unv = 0
        unv_reasons: dict[str, int] = {}
        for s in d["slices"]:
            z = int(s["slice"])
            for r in s.get("adjacency_eval", []):
                rows3d.append(bool(r["touching_3d"]))
                src_cand = resolve_name(str(r["pair_raw"][0]))
                dst_cand = resolve_name(str(r["pair_raw"][1]))
                combos = [(a, b) for a in src_cand for b in dst_cand
                          if a != b
                          and masks.get(a) is not None and masks[a].any()
                          and masks.get(b) is not None and masks[b].any()]
                vals = [v for v in (touching_2d(masks, a, b, z)
                                    for a, b in combos) if v is not None]
                rows2d.append(any(vals) if vals else None)
            for r in s.get("adjacency_unverifiable", []):
                n_unv += 1
                unv_reasons[r["reason"]] = unv_reasons.get(r["reason"], 0) + 1
        per_case[c] = {"rows3d": rows3d, "rows2d": rows2d,
                       "n_claimed": len(rows3d) + n_unv,
                       "n_unverifiable": n_unv,
                       "unverifiable_by_reason": unv_reasons}
    return per_case


def collect_e6(cases: list[str]) -> tuple[dict, list[dict]]:
    """E6：3D 与 2D 均取逐例缓存（2D 为 touching_2d_ref_slice，参考层 =
    银标准锚点层）；另收选层误差 frame_error。"""
    per_case = {}
    frame_rows = []
    for c in cases:
        fp = os.path.join(DIR_E6, f"{c}.json")
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            d = json.load(f)
        rows3d, rows2d = [], []
        n_unv = 0
        unv_reasons: dict[str, int] = {}
        for lv in d["levels"]:
            for r in lv.get("adjacency_eval", []):
                rows3d.append(bool(r["touching_3d"]))
                rows2d.append(r.get("touching_2d_ref_slice"))
            for r in lv.get("adjacency_unverifiable", []):
                n_unv += 1
                unv_reasons[r["reason"]] = unv_reasons.get(r["reason"], 0) + 1
            if lv.get("found") and lv.get("frame_error") is not None:
                frame_rows.append({"case": c, "level": lv["level"],
                                   "frame_error": int(lv["frame_error"])})
        per_case[c] = {"rows3d": rows3d, "rows2d": rows2d,
                       "n_claimed": len(rows3d) + n_unv,
                       "n_unverifiable": n_unv,
                       "unverifiable_by_reason": unv_reasons}
    return per_case, frame_rows


# ---------------------------------------------------------------- 汇总

def summarize_arm(name: str, per_case: dict, cases: list[str]) -> dict:
    cases = [c for c in cases if c in per_case]
    all3d = [v for c in cases for v in per_case[c]["rows3d"]]
    rows2d = [v for c in cases for v in per_case[c]["rows2d"]]
    eval2d = [v for v in rows2d if v is not None]
    k3, n3 = sum(all3d), len(all3d)
    k2, n2 = sum(eval2d), len(eval2d)
    case_prec = [np.mean(per_case[c]["rows3d"]) for c in cases
                 if per_case[c]["rows3d"]]
    n_claimed = sum(per_case[c]["n_claimed"] for c in cases)
    n_unv = sum(per_case[c].get("n_unverifiable", 0) for c in cases)
    unv_reasons: dict[str, int] = {}
    for c in cases:
        for r, n in per_case[c].get("unverifiable_by_reason", {}).items():
            unv_reasons[r] = unv_reasons.get(r, 0) + n
    out = {
        "n_cases": len(cases),
        "cases": cases,
        "3d_silver_micro": {
            "n_verifiable_pairs": n3,
            "n_touching_3d": k3,
            "precision": round(k3 / n3, 4) if n3 else None,
            "wilson_ci95": list(wilson(k3, n3)),
            "per_case_precision_mean": round(float(np.mean(case_prec)), 4)
            if case_prec else None,
            "per_case_precision_sd": round(float(np.std(case_prec, ddof=1)), 4)
            if len(case_prec) > 1 else None,
        },
        "claims": {
            "n_claimed_total": n_claimed,
            "n_verifiable": n3,
            "n_unverifiable": n_unv,
            "unverifiable_frac_of_claimed": round(n_unv / n_claimed, 4)
            if n_claimed else None,
            "unverifiable_by_reason": unv_reasons or None,
            "mean_verifiable_pairs_per_case": round(n3 / len(cases), 2)
            if cases else None,
        },
        "2d_display_slice": {
            "n_claims_with_2d_attempt": len(rows2d),
            "n_evaluable": n2,
            "n_undecidable_excluded": len(rows2d) - n2,
            "n_touching_2d": k2,
            "precision_2d": round(k2 / n2, 4) if n2 else None,
            "wilson_ci95": list(wilson(k2, n2)),
        },
    }
    print(f"[{name}] cases={len(cases)} claimed={n_claimed} verifiable={n3} "
          f"3D={out['3d_silver_micro']['precision']} "
          f"2D evaluable={n2}/{len(rows2d)} "
          f"2D={out['2d_display_slice']['precision_2d']}")
    return out


def paired_compare(name: str, arm_a: dict, arm_b: dict, rng) -> dict:
    """病例级配对（3D 口径）：共有病例上 micro 精度差 + 配对病例簇
    bootstrap CI（两臂同步重抽样同一批病例）+ 每病例精度差均值±SD。
    逐对 McNemar 不适用（声称对集合不同），仅病例级。"""
    shared = sorted(set(arm_a) & set(arm_b))
    shared = [c for c in shared if arm_a[c]["rows3d"] and arm_b[c]["rows3d"]]
    ka = sum(sum(arm_a[c]["rows3d"]) for c in shared)
    na = sum(len(arm_a[c]["rows3d"]) for c in shared)
    kb = sum(sum(arm_b[c]["rows3d"]) for c in shared)
    nb = sum(len(arm_b[c]["rows3d"]) for c in shared)
    pa, pb = ka / na, kb / nb
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        sa = rng.choice(shared, len(shared), replace=True)
        va = np.concatenate([arm_a[c]["rows3d"] for c in sa])
        vb = np.concatenate([arm_b[c]["rows3d"] for c in sa])
        diffs[i] = va.mean() - vb.mean()
    ci = [round(float(np.percentile(diffs, 2.5)), 4),
          round(float(np.percentile(diffs, 97.5)), 4)]
    d_case = np.array([np.mean(arm_a[c]["rows3d"]) - np.mean(arm_b[c]["rows3d"])
                       for c in shared])
    out = {
        "n_cases_paired": len(shared),
        "micro_precision_a": round(pa, 4), "micro_precision_b": round(pb, 4),
        "paired_micro_diff_a_minus_b": round(pa - pb, 4),
        "diff_ci95_paired_case_cluster_bootstrap": ci,
        "per_case_diff_mean": round(float(d_case.mean()), 4),
        "per_case_diff_sd": round(float(d_case.std(ddof=1)), 4),
        "mcnemar": "不适用：两臂声称对集合不同（不同输入/选层/掩码/自由叙述），"
                   "无法对齐为同一批声称的 2x2 表，只做病例级配对比较",
        "bootstrap": {"seed": SEED, "n_boot": N_BOOT,
                      "method": "paired case-cluster bootstrap on micro precision"},
    }
    print(f"[paired {name}] n={len(shared)} {pa:.4f} vs {pb:.4f} "
          f"diff={pa - pb:+.4f} CI={ci}")
    return out


def main():
    cases = sorted(os.path.basename(p)
                   for p in glob.glob(os.path.join(CASE_DIR, "valid_*"))
                   if os.path.isdir(p))
    print(f"20-case cohort: n={len(cases)} from {CASE_DIR}")
    rng = np.random.default_rng(SEED)

    arms: dict[str, dict] = {}
    arms["volume_tsmask_20"] = collect_engine_arm(DIR_TS, cases)
    arms["video_videomask_20"] = collect_engine_arm(DIR_VID, cases)
    arms["e5_gemini_slice_e2e_20"] = collect_e5(cases)
    e6_pc, frame_rows = collect_e6(cases)
    arms["e6_gemini_video_e2e_20"] = e6_pc

    summaries = {
        "volume_tsmask_20": summarize_arm("volume(tsmask|20)", arms["volume_tsmask_20"], cases),
        "video_videomask_20": summarize_arm("video(videomask|20)", arms["video_videomask_20"], cases),
        "e5_gemini_slice_e2e_20": summarize_arm("E5(slice e2e|20)", arms["e5_gemini_slice_e2e_20"], cases),
        "e6_gemini_video_e2e_20": summarize_arm("E6(video e2e|20)", arms["e6_gemini_video_e2e_20"], cases),
    }

    # 选层误差：仅 E6 需要自行定位层面；E5 层号精确给定，体积/视频通路
    # 层号由几何引擎确定性给出，两者均无选层误差概念。
    abs_err = [abs(r["frame_error"]) for r in frame_rows]
    slice_sel = {
        "e6_gemini_video_e2e_20": {
            "n_levels_evaluated": len(frame_rows),
            "frame_abs_err_mean": round(float(np.mean(abs_err)), 3) if abs_err else None,
            "frame_abs_err_median": float(np.median(abs_err)) if abs_err else None,
            "frame_abs_err_max": int(max(abs_err)) if abs_err else None,
            "frame_abs_err_le2_rate": round(float(np.mean([e <= 2 for e in abs_err])), 4)
            if abs_err else None,
            "note": "frame_error = 模型自报帧号 - 银标准锚点层号（逐例缓存，"
                    "frame i = slice i）；按层汇总见 results/e6_video_mllm.json "
                    "level_self_report",
            "per_level_detail": frame_rows,
        },
        "e5_gemini_slice_e2e_20": {"note": "层号由管线精确给定（渲染时即知），无选层误差"},
        "volume_tsmask_20": {"note": "层号由几何引擎确定性选出，无自报误差概念"},
        "video_videomask_20": {"note": "层号由几何引擎确定性选出，无自报误差概念"},
    }

    paired = {
        "volume_vs_video": paired_compare("volume vs video", arms["volume_tsmask_20"],
                                          arms["video_videomask_20"], rng),
        "volume_vs_e5": paired_compare("volume vs E5", arms["volume_tsmask_20"],
                                       arms["e5_gemini_slice_e2e_20"], rng),
        "volume_vs_e6": paired_compare("volume vs E6", arms["volume_tsmask_20"],
                                       arms["e6_gemini_video_e2e_20"], rng),
    }

    result = {
        "meta": {
            "script": "tools/unified_20case_compare.py",
            "date": "2026-10-06",
            "cohort": "data/ts_video_recon 下 20 例（= 视频通路 20 例 = E6 20 例 ⊂ tsmask 50 例）",
            "n_cases": len(cases),
            "seed": SEED, "n_boot": N_BOOT,
            "no_api_calls": True,
            "sources": {
                "volume": DIR_TS, "video": DIR_VID, "e5": DIR_E5, "e6": DIR_E6,
                "silver_masks": RG_BASE},
            "definitions": {
                "3d_silver_micro": "RadGenome 银标准 3D 掩码 1 体素膨胀接触，"
                                   "逐对结论取各臂既有缓存，四方口径一致",
                "2d_display_slice": "声称所在层（E6 为银标准锚点参考层）上 2D 1 体素"
                                    "膨胀接触；该层任一侧掩码为空/层号越界的声称"
                                    "不可判定并剔出分母",
            },
        },
        "arms": summaries,
        "slice_selection_error": slice_sel,
        "paired_comparisons_3d": paired,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)

    print("\n==== 汇总（20 例统一口径） ====")
    for name, s in summaries.items():
        m = s["3d_silver_micro"]
        print(f"{name:26s} 3D {m['precision']:.4f} {m['wilson_ci95']} "
              f"(k/n={m['n_touching_3d']}/{m['n_verifiable_pairs']}) "
              f"case {m['per_case_precision_mean']:.4f}±{m['per_case_precision_sd']:.4f} "
              f"| 2D {s['2d_display_slice']['precision_2d']} "
              f"(n={s['2d_display_slice']['n_evaluable']}) "
              f"| verifiable/case {s['claims']['mean_verifiable_pairs_per_case']}")
    print(f"E6 slice-selection |err|: mean={slice_sel['e6_gemini_video_e2e_20']['frame_abs_err_mean']} "
          f"median={slice_sel['e6_gemini_video_e2e_20']['frame_abs_err_median']} "
          f"le2={slice_sel['e6_gemini_video_e2e_20']['frame_abs_err_le2_rate']}")
    print(f"\nwritten -> {OUT}")


if __name__ == "__main__":
    main()
