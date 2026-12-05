"""SmartAtlas 论文正式统计检验与分层分析（全部从缓存真实计算）。

数据来源（全部为已有缓存，无任何 LLM 调用）：
  - data/mvp_batch/<组>/*_B3.json        逐对毗邻验证（adjacency_eval[_ts/_silver]）
  - data/mvp_batch/<组>/*_B1.json        逐点定位评估（b1_eval）
  - data/mvp_batch/<组>/judge/*.json     裁判逐层面评分
  - data/ts_external/per_case.csv        638 例外部验证逐例结果
  - data/RadGenome / data/ts_infer / data/ts_video_recon  掩码（仅用于误差分解与 fallback 判定）

用法：PYTHONPATH=. .venv/bin/python tools/stats_tests.py [--skip-decomp]
输出：results/stats_tests.json + stdout 报告；误差分解示例图在 results/decomp_examples/
"""

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

OUT_DIR = "results"
SEED = 42
N_BOOT = 10_000
DRIFT_CAP = 522.0  # 与 smartatlas/evaluate.py 的封顶一致

FIVE = ["thoracic_inlet", "aortic_arch", "ap_window", "carina", "hilum_heart"]


# ---------------------------------------------------------------- 工具函数

def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


def two_prop_z(k1, n1, k2, n2):
    """独立两比例 z 检验（pooled 检验 + unpooled 差值正态近似 CI）。"""
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    se_pool = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se_pool
    p = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p1 - p2
    return {"p1": round(p1, 4), "p2": round(p2, 4),
            "diff": round(d, 4),
            "diff_ci95": [round(d - 1.959964 * se, 4), round(d + 1.959964 * se, 4)],
            "z": round(float(z), 3), "p": float(p)}


def mcnemar_exact(b, c):
    """b = 仅方法1对, c = 仅方法2对。精确二项检验。"""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": None}
    p = stats.binomtest(min(b, c), n, 0.5).pvalue
    return {"b": int(b), "c": int(c), "n_discordant": int(n), "p": float(p)}


def boot_diff_ci(x, y, rng, stat=np.mean):
    """独立样本 bootstrap 差值 CI（stat(x)-stat(y)）。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ds[i] = stat(rng.choice(x, len(x), replace=True)) - stat(
            rng.choice(y, len(y), replace=True))
    return [round(float(np.percentile(ds, 2.5)), 4),
            round(float(np.percentile(ds, 97.5)), 4)]


def boot_paired_diff_ci(d, rng):
    d = np.asarray(d, float)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ds[i] = rng.choice(d, len(d), replace=True).mean()
    return [round(float(np.percentile(ds, 2.5)), 4),
            round(float(np.percentile(ds, 97.5)), 4)]


def case_boot_precision_diff(rows_a, rows_b, rng):
    """病例簇 bootstrap：按病例重抽样后重算合并精确率之差 (a-b)。

    rows_a/rows_b: {case: [bool per pair]}
    """
    ca, cb = sorted(rows_a), sorted(rows_b)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        sa = rng.choice(ca, len(ca), replace=True)
        sb = rng.choice(cb, len(cb), replace=True)
        va = np.concatenate([rows_a[c] for c in sa])
        vb = np.concatenate([rows_b[c] for c in sb])
        ds[i] = va.mean() - vb.mean()
    return [round(float(np.percentile(ds, 2.5)), 4),
            round(float(np.percentile(ds, 97.5)), 4)]


# ---------------------------------------------------------------- 缓存读取

def load_b3_pairs(group, key):
    """返回 (rows, by_case, by_anchor)。row = dict(case, anchor, pair, ok)。"""
    rows, by_case, by_anchor = [], defaultdict(list), defaultdict(list)
    import glob
    for f in sorted(glob.glob(f"data/mvp_batch/{group}/*_B3.json")):
        d = json.load(open(f))
        case = d.get("case", os.path.basename(f)[:-8])
        for s in d["slices"]:
            for r in s.get(key, []):
                ok = bool(r["touching_3d"])
                row = {"case": case, "slice": s["slice"],
                       "anchor": s["anchor"], "pair": tuple(r["pair"]), "ok": ok}
                rows.append(row)
                by_case[case].append(ok)
                for a in s["anchor"].split("+"):
                    by_anchor[a].append(ok)
    return rows, by_case, by_anchor


def load_b1_points(group):
    """逐点 (hit_top_left, drift_top_left_capped)。"""
    import glob
    pts = []
    for f in sorted(glob.glob(f"data/mvp_batch/{group}/*_B1.json")):
        d = json.load(open(f))
        for s in d["slices"]:
            for r in s.get("b1_eval", []):
                if not r.get("matched"):
                    continue
                hit = bool(r["point_in_mask"])
                dr = None if hit else min(r["drift_voxels"], DRIFT_CAP)
                pts.append({"hit": hit, "drift": dr})
    return pts


def load_judge(group):
    """{(case, slice): result dict}"""
    import glob
    out = {}
    for f in sorted(glob.glob(f"data/mvp_batch/{group}/judge/*_judge.json")):
        d = json.load(open(f))
        for s in d["slices"]:
            out[(d["case"], s["slice"])] = s["judge"]["result"]
    return out


def anchor_case_stats(group):
    """从 B3 缓存的 slices[].anchor 推导逐例五锚点检出与顺序单调性。"""
    import glob
    per_case = {}
    for f in sorted(glob.glob(f"data/mvp_batch/{group}/*_B3.json")):
        d = json.load(open(f))
        anchors = [s["anchor"] for s in d["slices"]]
        found = {x for a in anchors for x in a.split("+")}
        ranks = [FIVE.index(a.split("+")[0]) for a in anchors
                 if a.split("+")[0] in FIVE]
        mono = all(b >= a for a, b in zip(ranks, ranks[1:]))
        per_case[d["case"]] = {
            "anchors": anchors,
            "all_five": all(a in found for a in FIVE),
            "monotonic": mono,
            **{f"has_{a}": a in found for a in FIVE}}
    return per_case


# ---------------------------------------------------------------- 各检验

def test_unconstrained_vs_constrained(res):
    """无约束 LLM（仅论文汇总数字，无逐对缓存） vs 几何约束银标准（300 例缓存）。

    配对判定：无约束臂（50 例，7,916 对）在磁盘上无逐对/逐例缓存
    （全盘搜索 data/ 未见 0.657/7916 对应的明细；MVP结果汇总.md 只有聚合行），
    且即便与同 50 例的约束臂（3,375 对）相比，两臂声称的结构对集合本身不同
    （LLM 自由判断时声称的对与几何引擎给出的对不一一对应），
    无法构造逐对 2x2 表 -> McNemar 不适用，按独立样本两比例 z 检验处理。
    """
    k_unc, n_unc = round(0.657 * 7916), 7916  # 仅聚合数字；k 由 65.7% 反推（±1 不影响结论）
    rows, by_case, _ = load_b3_pairs("gpt-4o-mini", "adjacency_eval")
    k_con = sum(r["ok"] for r in rows)
    n_con = len(rows)
    t = two_prop_z(k_con, n_con, k_unc, n_unc)
    t.update({
        "test": "two-proportion z-test (independent)",
        "pairing": "不可配对：无约束臂无逐对缓存，且两臂声称对集合不同（非同一批对）",
        "n_constrained": n_con, "k_constrained": k_con,
        "n_unconstrained": n_unc, "k_unconstrained": k_unc,
        "note": "无约束臂 k 由论文聚合 65.7%×7916 反推；逐对明细缓存不存在",
        "source": ("无约束: 论文 Table 2 / 肺癌gpt项目/SmartAtlas_论文1_MVP结果汇总.md; "
                   "约束: data/mvp_batch/gpt-4o-mini/*_B3.json adjacency_eval")})
    res["A1_unconstrained_vs_constrained"] = t


def test_video_vs_volume(res, rng):
    """视频端到端 89.3%（20 例）vs 容积端到端 90.2%（50 例），银标准核验口径。

    配对判定：视频臂 20 例是容积臂 50 例的子集（同一批患者），但两臂的输入容积、
    选层、掩码、LLM 声称全部不同，声称对无法一一对应 -> 主分析按独立样本；
    另按共有 20 例做病例级配对敏感性分析。
    """
    rows_v, _, _ = load_b3_pairs("gpt-4o-mini-videomask", "adjacency_eval_silver")
    rows_t, _, _ = load_b3_pairs("gpt-4o-mini-tsmask", "adjacency_eval_silver")
    kv, nv = sum(r["ok"] for r in rows_v), len(rows_v)
    kt, nt = sum(r["ok"] for r in rows_t), len(rows_t)
    t = two_prop_z(kv, nv, kt, nt)
    by_case_v = defaultdict(list)
    by_case_t = defaultdict(list)
    for r in rows_v:
        by_case_v[r["case"]].append(r["ok"])
    for r in rows_t:
        by_case_t[r["case"]].append(r["ok"])
    t["diff_ci95_case_bootstrap"] = case_boot_precision_diff(
        by_case_v, by_case_t, rng)
    t.update({
        "test": "two-proportion z-test (independent) + case-cluster bootstrap CI",
        "pairing": "声称对不可一一对应（不同输入/选层/掩码）-> 独立样本为主；"
                   "视频臂 20 例 ⊂ 容积臂 50 例，另做病例级配对敏感性",
        "n_video_pairs": nv, "n_volume_pairs": nt,
        "source": "data/mvp_batch/gpt-4o-mini-{videomask,tsmask}/*_B3.json adjacency_eval_silver"})

    shared = sorted(set(by_case_v) & set(by_case_t))
    pv = np.array([np.mean(by_case_v[c]) for c in shared])
    pt = np.array([np.mean(by_case_t[c]) for c in shared])
    d = pv - pt
    wil = stats.wilcoxon(d, zero_method="zsplit")
    t["sensitivity_paired_20cases"] = {
        "mean_case_precision_video": round(float(pv.mean()), 4),
        "mean_case_precision_volume": round(float(pt.mean()), 4),
        "mean_diff": round(float(d.mean()), 4),
        "diff_ci95_paired_bootstrap": boot_paired_diff_ci(d, rng),
        "wilcoxon_p": float(wil.pvalue),
        "note": "病例级精确率配对（同一患者两臂），Wilcoxon 符号秩 + 配对 bootstrap"}
    res["A2_video_vs_volume"] = t


def mcnemar_dual_mask(res, group, name):
    """同组 ts_masks vs silver 两套核验（同一批声称对）：McNemar。

    逐对按 (case, slice, pair) 对齐；两侧核验各自会跳过掩码集中不存在的
    结构名，因此先报告对齐情况，再对交集做精确 McNemar。
    """
    import glob
    both, only_ts, only_sv = {}, 0, 0
    for f in sorted(glob.glob(f"data/mvp_batch/{group}/*_B3.json")):
        d = json.load(open(f))
        for si, s in enumerate(d["slices"]):
            t = {(d["case"], si, tuple(r["pair"])): r["touching_3d"]
                 for r in s.get("adjacency_eval_ts", [])}
            v = {(d["case"], si, tuple(r["pair"])): r["touching_3d"]
                 for r in s.get("adjacency_eval_silver", [])}
            for k in t.keys() - v.keys():
                only_ts += 1
            for k in v.keys() - t.keys():
                only_sv += 1
            for k in t.keys() & v.keys():
                both[k] = (t[k], v[k])
    b = sum(1 for tv, vv in both.values() if tv and not vv)
    c = sum(1 for tv, vv in both.values() if vv and not tv)
    m = mcnemar_exact(b, c)
    agree = sum(1 for tv, vv in both.values() if tv == vv)
    m.update({
        "group": group,
        "test": "McNemar exact (paired, same claimed pairs verified under two mask sets)",
        "pairing": "天然配对：同一批 LLM 声称对分别在 TS 掩码与 RadGenome 银标准掩码上核验",
        "n_aligned_pairs": len(both), "n_agree": agree,
        "n_only_in_ts_eval": only_ts, "n_only_in_silver_eval": only_sv,
        "b_ts_pass_silver_fail": m["b"], "c_silver_pass_ts_fail": m["c"],
        "p": m["p"],
        "precision_ts": round(sum(1 for tv, _ in both.values() if tv) / len(both), 4),
        "precision_silver": round(sum(1 for _, vv in both.values() if vv) / len(both), 4),
        "source": f"data/mvp_batch/{group}/*_B3.json adjacency_eval_ts/_silver"})
    res[name] = m


def test_drift(res, rng):
    """gpt-4o-mini (300 例) vs gpt-4o (198 例) 漂移：独立样本。

    配对判定：两组为不同病例集（300 例 vs 198 例独立批次）且逐点预测
    不共享 -> 独立样本两比例检验 + Mann-Whitney。
    """
    pm = load_b1_points("gpt-4o-mini")
    p4 = load_b1_points("gpt-4o")
    km, nm = sum(1 for p in pm if not p["hit"]), len(pm)
    k4, n4 = sum(1 for p in p4 if not p["hit"]), len(p4)
    t = two_prop_z(km, nm, k4, n4)  # 漂移率
    dm = np.array([p["drift"] for p in pm if not p["hit"]])
    d4 = np.array([p["drift"] for p in p4 if not p["hit"]])
    u = stats.mannwhitneyu(dm, d4, alternative="two-sided")
    t.update({
        "test_rate": "two-proportion z-test on drift rate (independent)",
        "pairing": "不同病例集、逐点预测不共享 -> 独立样本",
        "drift_rate_mini": round(km / nm, 4), "n_mini": nm,
        "drift_rate_4o": round(k4 / n4, 4), "n_4o": n4,
        "median_drift_mini": float(np.median(dm)),
        "median_drift_4o": float(np.median(d4)),
        "median_diff": round(float(np.median(dm) - np.median(d4)), 2),
        "median_diff_ci95_bootstrap": boot_diff_ci(dm, d4, rng, np.median),
        "mannwhitney_U": float(u.statistic), "mannwhitney_p": float(u.pvalue),
        "note": "origin_top_left 口径（论文主口径）；漂移距离仅取未命中点，封顶 522 体素",
        "source": "data/mvp_batch/gpt-4o-mini/*_B1.json, data/mvp_batch/gpt-4o/*_B1.json b1_eval"})
    res["B_drift"] = t


def test_judge(res, rng):
    """Judge v1 -> v2：先判定是否同一批层面，同则配对检验。"""
    v1 = load_judge("gpt-4o-mini")
    v2 = load_judge("gpt-4o-mini-v2")
    same_keys = set(v1) == set(v2)
    out = {"pairing": (f"v1 与 v2 的 (case,slice) 键完全相同（各 {len(v1)} 个层面）"
                       if same_keys else "键不同"),
           "paired": same_keys,
           "source": "data/mvp_batch/gpt-4o-mini/judge/, data/mvp_batch/gpt-4o-mini-v2/judge/"}
    keys = sorted(set(v1) & set(v2))
    out["n_paired_slices"] = len(keys)
    for metric in ["accuracy", "completeness", "teaching_quality"]:
        a = np.array([v1[k][metric] for k in keys], float)
        b = np.array([v2[k][metric] for k in keys], float)
        ge4_a, ge4_b = a >= 4, b >= 4
        mc = mcnemar_exact(int((~ge4_a & ge4_b).sum()), int((ge4_a & ~ge4_b).sum()))
        wil = stats.wilcoxon(b - a, zero_method="zsplit")
        out[metric] = {
            "pct_ge4_v1": round(float(ge4_a.mean()), 4),
            "pct_ge4_v2": round(float(ge4_b.mean()), 4),
            "mean_v1": round(float(a.mean()), 3), "mean_v2": round(float(b.mean()), 3),
            "mcnemar_b_v2improved": mc["b"], "mcnemar_c_v2worse": mc["c"],
            "mcnemar_p": mc["p"],
            "wilcoxon_p_raw_scores": float(wil.pvalue),
            "mean_diff": round(float((b - a).mean()), 3),
            "mean_diff_ci95_paired_bootstrap": boot_paired_diff_ci(b - a, rng)}
    res["C_judge_v1_v2"] = out


def case_level_success(res):
    import csv as csvmod
    rows = list(csvmod.DictReader(open("data/ts_external/per_case.csv")))
    ok = [r for r in rows if r["status"] == "ok"]
    all5 = [all(r[f"has_{a}"] == "1" for a in FIVE) for r in ok]
    all5m = [a and r["ordering_monotonic"] == "1" for a, r in zip(all5, ok)]
    out = {
        "external_ts_638": {
            "n": len(ok),
            "all_five_anchors": {"k": int(sum(all5)), "rate": round(float(np.mean(all5)), 4),
                                 "wilson_ci95": wilson(int(sum(all5)), len(all5))},
            "all_five_and_monotonic": {"k": int(sum(all5m)), "rate": round(float(np.mean(all5m)), 4),
                                       "wilson_ci95": wilson(int(sum(all5m)), len(all5m))},
            "per_anchor": {a: {"k": sum(int(r[f"has_{a}"]) for r in ok),
                               "rate": round(float(np.mean([int(r[f"has_{a}"]) for r in ok])), 4)}
                           for a in FIVE},
            "source": "data/ts_external/per_case.csv"}}
    for group, label in [("gpt-4o-mini-tsmask", "tsmask_50_endtoend"),
                         ("gpt-4o-mini-videomask", "videomask_20_endtoend")]:
        pc = anchor_case_stats(group)
        n = len(pc)
        k5 = sum(p["all_five"] for p in pc.values())
        km = sum(p["all_five"] and p["monotonic"] for p in pc.values())
        out[label] = {
            "n": n,
            "all_five_anchors": {"k": int(k5), "rate": round(k5 / n, 4),
                                 "wilson_ci95": wilson(k5, n)},
            "all_five_and_monotonic": {"k": int(km), "rate": round(km / n, 4),
                                       "wilson_ci95": wilson(km, n)},
            "per_anchor": {a: round(float(np.mean(
                [p[f"has_{a}"] for p in pc.values()])), 4) for a in FIVE},
            "source": f"data/mvp_batch/{group}/*_B3.json slices[].anchor（缓存的几何选层）"}
    out["radgenome_300_main_batch"] = {
        "available": False,
        "reason": ("300 例主批次运行于 v1 锚点定义（aorta_max/pulmonary_art_max/carina/"
                   "rml_max/heart_max），并非经典五层面；缓存中没有该批次的"
                   "经典五层面逐例几何输出，无法获得'五锚点全检出+单调'指标。"
                   "v1 锚点检出率见 stratified 部分。")}
    res["D_case_level_success"] = out


def stratified_by_anchor(res):
    out = {}
    for group, key, label in [
            ("gpt-4o-mini-tsmask", "adjacency_eval_silver", "tsmask_50_silver"),
            ("gpt-4o-mini-tsmask", "adjacency_eval_ts", "tsmask_50_ts_masks_ref"),
            ("gpt-4o-mini-videomask", "adjacency_eval_silver", "videomask_20_silver"),
            ("gpt-4o-mini", "adjacency_eval", "main300_silver_v1_anchors")]:
        _, _, by_anchor = load_b3_pairs(group, key)
        out[label] = {
            a: {"n": len(v), "k": int(sum(v)),
                "precision": round(float(np.mean(v)), 4),
                "wilson_ci95": wilson(int(sum(v)), len(v))}
            for a, v in sorted(by_anchor.items())}
        out[label]["_source"] = f"data/mvp_batch/{group}/*_B3.json {key}，按 slices[].anchor 分组"
        if group == "gpt-4o-mini":
            out[label]["_caveat"] = ("主批次为 v1 锚点（aorta_max/pulmonary_art_max/carina/"
                                     "rml_max/heart_max），与经典五层面定义不同，不可直接对比")
    res["E_stratified_by_anchor"] = out


def fallback_analysis(res):
    """aortic arch fallback（SVC 缺失 -> 隆突头侧主动脉最大截面）触发频率。

    缓存输出（B3 json / geometry_out / per_case.csv）均未记录选层方法标志，
    但 fallback 分支由 'superior_vena_cava 掩码缺失或为空' 唯一决定
    （atlas_pipeline.select_key_slices），因此从掩码存在性确定性回推。
    """
    import csv as csvmod
    import glob
    import nibabel as nib

    def svc_status(root, cases):
        st = {}
        for c in cases:
            p = os.path.join(root, c, "superior_vena_cava.nii.gz")
            if not os.path.exists(p):
                st[c] = "no_file"
                continue
            st[c] = "present" if nib.load(p).get_fdata().max() > 0.5 else "empty"
        return st

    out = {"recorded_in_cache": False,
           "derivation": "fallback 由 SVC 掩码缺失/为空唯一触发（select_key_slices 代码路径），"
                         "故以掩码存在性回推；逐例 method 标志未记录，若需直接记录需插桩重跑"}
    # TS 外部 638：入组即要求 SVC 非零（run_ts_external.py 的 core 过滤）
    core = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
            "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea", "heart",
            "aorta", "esophagus", "superior_vena_cava"]
    cov = [r for r in csvmod.DictReader(open("data/coverage.csv"))
           if all(r.get(c, "0") not in ("0", "") for c in core)]
    out["external_638"] = {"fallback_cases": 0, "n": len(cov),
                           "note": "638 例入组条件即 SVC 掩码非零（coverage.csv），fallback 按构造不触发",
                           "source": "data/coverage.csv + tools/run_ts_external.py"}
    # geometry_out 全量 TS
    n = nosvc = 0
    for f in glob.glob("data/geometry_out/s*.json"):
        d = json.load(open(f))
        n += 1
        if "superior_vena_cava" not in d["structures_found"]:
            nosvc += 1
    out["geometry_out_full_ts"] = {"n": n, "no_svc_file": nosvc,
                                   "source": "data/geometry_out/s*.json structures_found"}
    # tsmask 50 / videomask 20：实测掩码存在且非空
    for group, root, label in [("gpt-4o-mini-tsmask", "data/ts_infer", "tsmask_50"),
                               ("gpt-4o-mini-videomask", "data/ts_video_recon", "videomask_20")]:
        cases = sorted(os.path.basename(f)[:-8]
                       for f in glob.glob(f"data/mvp_batch/{group}/*_B3.json"))
        st = svc_status(root, cases)
        n_fb = sum(1 for v in st.values() if v != "present")
        out[label] = {"n": len(cases), "fallback_cases": n_fb,
                      "non_present_cases": [c for c, v in st.items() if v != "present"],
                      "source": f"{root}/<case>/superior_vena_cava.nii.gz 存在性与非空检验"}
    # RadGenome 银标准：SVC 掩码存在（已抽查非空）
    from smartatlas.atlas_pipeline import radgenome_paths
    cases = sorted(os.path.basename(f)[:-8]
                   for f in glob.glob("data/mvp_batch/gpt-4o-mini/*_B3.json"))
    miss = sum(0 if os.path.exists(os.path.join(
        radgenome_paths("data/RadGenome/dataset", c)[1],
        "superior vena cava.nii.gz")) else 1 for c in cases)
    out["radgenome_silver_300"] = {
        "n": len(cases), "svc_file_missing": miss,
        "note": "RadGenome 银标准掩码含 SVC（300/300 文件存在，抽查非空），"
                "且主批次使用 v1 锚点（aorta_max 即主动脉最大截面，为主定义而非回退），"
                "未经过 SVC->fallback 分支。",
        "source": "data/RadGenome/dataset/valid_anatomy_mask/seg_*/"}
    out["fallback_vs_nonfallback_comparison"] = (
        "所有已跑经典五层面定义的缓存队列（638/50/20 例）中 fallback 触发数为 0，"
        "无法比较 fallback 例与非 fallback 例的五层面全检出率差异；"
        "若需该比较，需在没有 SVC 的队列上插桩重跑。")
    res["F_fallback"] = out


def error_decomposition(res, render_examples=True):
    """TS 端到端组（90.2%）银标准核验失败对的逐对归类。

    类别（操作化定义，全部从缓存 + 掩码重算；优先级从上到下）：
      d_llm_overclaim: 声称对不在该层 geometry_touching_pairs（LLM 超出几何
                       事实清单的虚报）；子类 fabricated_even_in_ts = 连 TS 3D
                       核验也不通过
      a_2d_not_3d    : 在引擎 2D 事实清单内，但连 TS 3D 核验都不延续
                       （事实引擎 2D->3D 口径差）
      b_missing      : 银标准掩码中 src 或 dst 缺失/全空
      b_seg          : TS 3D 接触为真而银标准 3D 为假，且 Dice(TS,RG)<0.5
      b_boundary     : 同上但 Dice>=0.5，且银标准最小间隙 <=3 体素（边界级分割差）
      b_gap_gt3      : 同上且间隙 >3 体素（分割/几何实质不一致，多为小结构）
      c_name         : 声称对只出现在一侧核验（结构名在一套掩码中不存在）
    """
    import glob
    import nibabel as nib
    from scipy import ndimage

    fails = []   # 银标准失败对
    only_ts = only_sv = 0
    for f in sorted(glob.glob("data/mvp_batch/gpt-4o-mini-tsmask/*_B3.json")):
        d = json.load(open(f))
        for si, s in enumerate(d["slices"]):
            t = {tuple(r["pair"]): r["touching_3d"] for r in s.get("adjacency_eval_ts", [])}
            v = {tuple(r["pair"]): r["touching_3d"] for r in s.get("adjacency_eval_silver", [])}
            only_ts += len(t.keys() - v.keys())
            only_sv += len(v.keys() - t.keys())
            touching_2d = {tuple(p) for p in s.get("geometry_touching_pairs", [])}
            for pair, ok in v.items():
                if ok:
                    continue
                fails.append({"case": d["case"], "slice": s["slice"],
                              "anchor": s["anchor"], "pair": pair,
                              "ts_3d": t.get(pair),
                              "in_engine_2d_facts": (pair in touching_2d or
                                                     pair[::-1] in touching_2d)})
    from smartatlas.atlas_pipeline import radgenome_paths
    mask_cache = {}

    def rg_mask(case, name):
        k = ("rg", case, name)
        if k not in mask_cache:
            _, md = radgenome_paths("data/RadGenome/dataset", case)
            from smartatlas.vocab import CANONICAL
            rgname = CANONICAL.get(name, {}).get("rg")
            p = os.path.join(md, f"{rgname}.nii.gz") if rgname else None
            mask_cache[k] = (nib.load(p).get_fdata() > 0.5
                             if p and os.path.exists(p) else None)
        return mask_cache[k]

    def ts_mask(case, name):
        k = ("ts", case, name)
        if k not in mask_cache:
            p = f"data/ts_infer/{case}/{name}.nii.gz"
            mask_cache[k] = (nib.load(p).get_fdata() > 0.5
                             if os.path.exists(p) else None)
        return mask_cache[k]

    cats = Counter()
    detail = []
    for f in fails:
        src, dst = f["pair"]
        if not f["in_engine_2d_facts"]:
            cat = "d_llm_overclaim"
            f["overclaim_fabricated_even_in_ts"] = (f["ts_3d"] is False)
        elif f["ts_3d"] is False:
            cat = "a_2d_not_3d"
        else:
            ms, md_ = rg_mask(f["case"], src), rg_mask(f["case"], dst)
            if ms is None or md_ is None or not ms.any() or not md_.any():
                cat = "b_missing_in_silver"
            else:
                ts_s, ts_d = ts_mask(f["case"], src), ts_mask(f["case"], dst)

                def dice(a, b):
                    if a is None or b is None or not a.any() or not b.any():
                        return 0.0
                    return 2 * (a & b).sum() / (a.sum() + b.sum())
                dmin = min(dice(ts_s, ms), dice(ts_d, md_))
                # 银标准下最小间隙：逐步膨胀（1 已失败，试 2/3）
                gap1 = bool((ndimage.binary_dilation(ms, iterations=2) & md_).any())
                gap2 = bool((ndimage.binary_dilation(ms, iterations=3) & md_).any())
                f["dice_min"] = round(dmin, 3)
                f["silver_gap_voxels"] = 2 if gap1 else (3 if gap2 else ">3")
                if dmin < 0.5:
                    cat = "b_seg_dice_lt_0.5"
                elif gap1 or gap2:
                    cat = "b_boundary_le3vox"
                else:
                    cat = "b_gap_gt3vox"
        cats[cat] += 1
        f["category"] = cat
        detail.append(f)

    n_fail = len(fails)
    out = {
        "group": "gpt-4o-mini-tsmask（90.2% 臂，银标准核验）",
        "n_pairs_total": 2323, "n_fail": n_fail,
        "fail_rate": round(n_fail / 2323, 4),
        "name_resolution_asymmetric": {
            "only_in_ts_eval": only_ts, "only_in_silver_eval": only_sv,
            "note": "声称对只在一套掩码核验中出现 = 结构名在另一掩码集中不存在"
                    "（c 类，不计入 2323 的分母差异）"},
        "categories": {c: {"n": cats[c], "pct_of_failures": round(cats[c] / n_fail, 4)}
                       for c in sorted(cats)},
        "llm_overclaim_beyond_engine_facts": {
            "n": cats["d_llm_overclaim"],
            "fabricated_even_in_ts": sum(
                1 for f in detail
                if f["category"] == "d_llm_overclaim"
                and f.get("overclaim_fabricated_even_in_ts")),
            "note": "不在该层 geometry_touching_pairs 清单内的声称 = LLM 违反约束；"
                    "其中连 TS 3D 核验也不通过者记 fabricated_even_in_ts"},
        "source": "data/mvp_batch/gpt-4o-mini-tsmask/*_B3.json + RadGenome/ts_infer 掩码重算"}
    res["G_error_decomposition"] = out
    with open(os.path.join(OUT_DIR, "decomp_failures_detail.json"), "w",
              encoding="utf-8") as fh:
        json.dump(detail, fh, ensure_ascii=False, indent=1, default=str)

    if render_examples:
        _render_decomp_examples(detail, rg_mask, ts_mask)
    return detail


def _render_decomp_examples(detail, rg_mask, ts_mask):
    """每类抽 1 对渲染 TS/RG 轮廓叠加图，供人工核对归类合理性。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(OUT_DIR, "decomp_examples"), exist_ok=True)
    seen = set()
    picked = []
    for f in detail:
        if f["category"] not in seen:
            seen.add(f["category"])
            picked.append(f)
    for f in picked[:6]:
        case, z, (src, dst) = f["case"], f["slice"], f["pair"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, loader, title in [(axes[0], ts_mask, "TS masks"),
                                  (axes[1], rg_mask, "silver (RadGenome)")]:
            ma, mb = loader(case, src), loader(case, dst)
            ax.set_title(f"{title} z={z}")
            ax.imshow(np.zeros((403, 403)), cmap="gray", vmin=0, vmax=1)
            for m, color in [(ma, "r"), (mb, "g")]:
                if m is not None and m[:, :, z].any():
                    ax.contour(m[:, :, z].T, levels=[0.5], colors=color)
            ax.legend([f"{src} (r)", f"{dst} (g)"], fontsize=6)
        fig.suptitle(f"{case} {f['category']} anchor={f['anchor']}\n"
                     f"ts_3d={f['ts_3d']} dice_min={f.get('dice_min')} "
                     f"gap={f.get('silver_gap_voxels')}")
        out = os.path.join(OUT_DIR, "decomp_examples",
                           f"{f['category']}_{case}_z{z}_{src}__{dst}.png")
        fig.savefig(out, dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(f"  example -> {out}")


# ---------------------------------------------------------------- main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    skip_decomp = "--skip-decomp" in sys.argv
    rng = np.random.default_rng(SEED)
    res = {"meta": {"date": "2026-09-16", "n_bootstrap": N_BOOT, "seed": SEED,
                    "script": "tools/stats_tests.py"}}
    print("== A1 无约束 vs 几何约束 ==")
    test_unconstrained_vs_constrained(res)
    print("== A2 视频 vs 容积 ==")
    test_video_vs_volume(res, rng)
    print("== A3 videomask 双掩码 McNemar ==")
    mcnemar_dual_mask(res, "gpt-4o-mini-videomask", "A3_videomask_ts_vs_silver")
    print("== A4 tsmask 双掩码 McNemar（同设计，补充） ==")
    mcnemar_dual_mask(res, "gpt-4o-mini-tsmask", "A4_tsmask_ts_vs_silver")
    print("== B drift ==")
    test_drift(res, rng)
    print("== C judge v1->v2 ==")
    test_judge(res, rng)
    print("== D case-level 成功率 ==")
    case_level_success(res)
    print("== E 按层面分层 ==")
    stratified_by_anchor(res)
    print("== F fallback ==")
    fallback_analysis(res)
    if skip_decomp:
        res["G_error_decomposition"] = "skipped (--skip-decomp)"
    else:
        print("== G 90.2% 误差分解 ==")
        error_decomposition(res)

    with open(os.path.join(OUT_DIR, "stats_tests.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(f"\nwritten -> {OUT_DIR}/stats_tests.json")


if __name__ == "__main__":
    main()
