"""视频重建 pseudo-volume 的"一帧=一层、均匀 3mm"假设失效的敏感性实验。

近似假设（务必在报告中引用）：
  GPU 不可用、TotalSegmentator 重推理不可行，因此本实验不重新分割，
  而是在已有视频重建掩码栈（data/ts_video_recon/）上做 z 轴几何退化
  （丢帧/重复帧/变速滚动）。丢帧/重复/变速对体素序列的真实效应就是
  层的缺失/重复/非均匀采样，掩码栈的同步退化是该效应的几何等价模拟。
  容积数据不参与任何指标（纯几何分析），故只对掩码做变换；
  容积的 z 变换与掩码相同，省略不影响结果。

退化模型（沿 z 轴，掩码同步操作，affine 保持不变——模拟"pipeline 不知道
录屏丢帧/变速、仍按均匀 3mm 解读"的真实情形）：
  - drop:   均匀随机丢 rate 比例层
  - dup:    随机插入 rate 比例重复层（拷贝已有层）
  - warp:   分段线性速度场重采样 z 轴（层数不变，局部重复+跳层），
            mild = 速度波动 ±30%，strong = ±60%

坐标映射方法：
  每次退化记录 orig_map（长度 = 退化后层数）：退化后第 z' 层来自原始的
  第 orig_map[z'] 层（warp 为浮点位置，掩码取最近层采样）。
  退化后选中的层面 z' 先映射回原始坐标 orig_map[z']，再与基线层面
  z_base 求绝对偏移（单位：原始层数）。丢帧后 slice index 整体平移，
  直接比 index 会严重高估漂移，故必须经 orig_map 映射。

指标（逐例、逐档、跨种子汇总 mean±SD）：
  - mean_abs_offset: 五锚点层面的平均绝对偏移（层）
  - all_within_2:    该例该种子下基线检出的全部锚点均检出且偏移 ≤2 层
  - anchor_loss:     基线存在的锚点在退化后无法检出的比例
  - adj_2d_pairs / adj_3d_consistent: 选中层面上 2D touching pairs 中
    在退化体数据 3D 下仍接触（1 体素膨胀判定）的一致率

用法：cd <project-root> && PYTHONPATH=. .venv/bin/python tools/frame_drop_sensitivity.py [n_workers]
输出：results/frame_drop.json + paper_figs/fig_frame_drop.png
"""

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from smartatlas.atlas_pipeline import load_case, select_key_slices
from smartatlas.slice_render import slice_touching_pairs

VR_DIR = "data/ts_video_recon"
OUT_JSON = "results/frame_drop.json"
OUT_FIG = "paper_figs/fig_frame_drop.png"

DROP_RATES = [0.05, 0.10, 0.20]
DUP_RATES = [0.05, 0.10, 0.20]
WARP_STRENGTHS = [0.3, 0.6]   # 速度波动幅度（±比例）
N_SEEDS = 5


# ---------------- 退化模型 ----------------

def degrade_drop(n, rate, rng):
    """随机丢层。返回 (keep_idx, orig_map)。"""
    n_keep = n - int(round(rate * n))
    keep = np.sort(rng.choice(n, size=n_keep, replace=False))
    return keep, keep.astype(float)


def degrade_dup(n, rate, rng):
    """随机插入重复层。返回 (stack_idx, orig_map)。"""
    n_dup = int(round(rate * n))
    orig_map = list(range(n))
    if n_dup:
        dup_src = rng.choice(n, size=n_dup, replace=True)
        dup_pos = rng.integers(0, n + 1, size=n_dup)
        for pos, src in sorted(zip(dup_pos, dup_src), key=lambda t: -t[0]):
            orig_map.insert(int(pos), int(src))
    idx = np.array(orig_map)
    return idx, idx.astype(float)


def degrade_warp(n, strength, rng, n_segments=6):
    """分段线性变速滚动：层数不变，帧 k 对应原始位置 p(k)（单调、斜率不均）。

    速度在控制点采样 s ~ U(1-strength, 1+strength)，段内线性插值，
    累积积分后归一化到 [0, n-1]。速度高处跳层（等效丢帧），低处重复。
    返回 (stack_idx 最近层, orig_map 浮点位置)。
    """
    cp_x = np.linspace(0, n - 1, n_segments + 1)
    speeds = rng.uniform(1 - strength, 1 + strength, size=n_segments + 1)
    k = np.arange(n)
    v = np.interp(k, cp_x, speeds)          # 每帧滚动速度
    p = np.concatenate([[0.0], np.cumsum(v[:-1])])
    p = p / p[-1] * (n - 1)                  # 归一化到完整 z 范围
    idx = np.clip(np.round(p).astype(int), 0, n - 1)
    return idx, p


def apply_degradation(masks, stack_idx):
    """掩码栈按 stack_idx 沿 z 重采样（最近层），丢弃变空的结构。"""
    out = {}
    for name, m in masks.items():
        d = m[:, :, stack_idx]
        if d.any():
            out[name] = d
    return out


# ---------------- 指标 ----------------

def anchor_dict(selected):
    """select_key_slices 输出 -> {anchor: slice}，合并条目（'a+b'）拆分到每个锚点。"""
    out = {}
    for s in selected:
        for a in s["anchor"].split("+"):
            out[a] = s["slice"]
    return out


def touching_3d(mask_a, mask_b):
    """3D 接触判定（1 体素膨胀），裁剪到联合包围盒加速。"""
    coords_a = np.argwhere(mask_a)
    coords_b = np.argwhere(mask_b)
    lo = np.minimum(coords_a.min(0), coords_b.min(0)) - 2
    hi = np.maximum(coords_a.max(0), coords_b.max(0)) + 3
    sl = tuple(slice(max(l, 0), min(h, s))
               for l, h, s in zip(lo, hi, mask_a.shape))
    a = mask_a[sl]
    b = mask_b[sl]
    return bool((ndimage.binary_dilation(a, iterations=1) & b).any())


def run_geometry(masks, affine):
    """单次几何分析：五锚点层面 + 选中层面 2D 邻接对及其 3D 一致性。

    返回 {"anchors": {anchor: slice}, "n_slices_sel": int,
          "adj_pairs": int, "adj_touch3d": int,
          "pair_set": ["a|b", ...] 选中层面上出现过的唯一结构对}；
    masks 为空返回 None。
    """
    if not masks:
        return None
    selected = select_key_slices(masks, affine)
    adj_pairs, adj_touch3d, verified = 0, 0, {}
    pair_set = set()
    for s in selected:
        z = s["slice"]
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        for a, b in slice_touching_pairs(mask_slices):
            key = (a, b)
            pair_set.add(f"{a}|{b}")
            if key not in verified:
                verified[key] = touching_3d(masks[a], masks[b])
            adj_pairs += 1
            adj_touch3d += int(verified[key])
    return {"anchors": anchor_dict(selected), "n_slices_sel": len(selected),
            "adj_pairs": adj_pairs, "adj_touch3d": adj_touch3d,
            "pair_set": sorted(pair_set)}


def pair_f1(pairs_a, pairs_b):
    """两个结构对集合的 F1（|交集| 调和平均）；均空返回 None。"""
    sa, sb = set(pairs_a), set(pairs_b)
    if not sa and not sb:
        return None
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    return 2 * inter / (len(sa) + len(sb))


def compare(base, deg, orig_map):
    """退化结果 vs 基线：逐锚点偏移（映射回原始坐标系）与锚点丢失。"""
    offsets, lost = {}, []
    for anchor, z_base in base["anchors"].items():
        if anchor not in deg["anchors"]:
            lost.append(anchor)
        else:
            z_deg = deg["anchors"][anchor]
            offsets[anchor] = abs(float(orig_map[z_deg]) - z_base)
    return offsets, lost


# ---------------- 主流程 ----------------

def summarize(records):
    """汇总一档条件（跨例跨种子）。"""
    offsets = [o for r in records for o in r["offsets"].values()]
    all_w2 = [r["all_within_2"] for r in records]
    lost = [r["n_lost"] for r in records]
    present = [r["n_base_anchors"] for r in records]
    pairs = sum(r["adj_pairs"] for r in records)
    touch = sum(r["adj_touch3d"] for r in records)
    deltas = [r["adj_consistency"] - r["base_adj_consistency"]
              for r in records if r["adj_pairs"] > 0 and r["base_adj_pairs"] > 0]
    f1s = [r["adj_pair_f1"] for r in records if r["adj_pair_f1"] is not None]

    def ms(vals):
        return {"mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals)), 4)} if vals else None

    return {
        "n_runs": len(records),
        "mean_abs_offset": ms(offsets),
        "pct_all_anchors_within_2": round(float(np.mean(all_w2)), 4) if all_w2 else None,
        "anchor_loss_rate": round(sum(lost) / max(sum(present), 1), 4),
        "adjacency": {
            "n_2d_pairs": pairs,
            "consistency_3d": round(touch / pairs, 4) if pairs else None,
            "delta_vs_baseline": ms(deltas),
            "pair_set_f1_vs_baseline": ms(f1s),
        },
    }


def process_case(case):
    """单例全流程（worker 进程内运行）：基线 + 全部退化档 × 种子。

    返回 (case, baseline_dict, records_dict {(kind,param): [records]})。"""
    vol = os.path.join(VR_DIR, f"_recon_{case}.nii.gz")
    _, masks, affine = load_case(vol, os.path.join(VR_DIR, case), "ts",
                                 load_volume=False)
    n = next(iter(masks.values())).shape[2]
    base = run_geometry(masks, affine)
    base["adj_consistency"] = (base["adj_touch3d"] / base["adj_pairs"]
                               if base["adj_pairs"] else None)
    baseline = {"n_slices": n, "anchors": base["anchors"],
                "n_slices_sel": base["n_slices_sel"],
                "adj_pairs": base["adj_pairs"],
                "adj_touch3d": base["adj_touch3d"],
                "adj_consistency": base["adj_consistency"],
                "pair_set": base["pair_set"]}

    records = {}
    for kind, param in CONDITIONS:
        recs = []
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(zlib.crc32(
                f"{case}|{kind}|{param}|{seed}".encode()))
            if kind == "drop":
                idx, orig_map = degrade_drop(n, param, rng)
            elif kind == "dup":
                idx, orig_map = degrade_dup(n, param, rng)
            else:
                idx, orig_map = degrade_warp(n, param, rng)
            deg_masks = apply_degradation(masks, idx)
            deg = run_geometry(deg_masks, affine)
            if deg is None:
                continue
            offsets, lost = compare(base, deg, orig_map)
            all_w2 = (not lost) and all(o <= 2 for o in offsets.values()) \
                and len(offsets) == len(base["anchors"])
            recs.append({
                "case": case, "seed": seed,
                "offsets": offsets, "n_lost": len(lost),
                "n_base_anchors": len(base["anchors"]),
                "all_within_2": bool(all_w2),
                "adj_pairs": deg["adj_pairs"],
                "adj_touch3d": deg["adj_touch3d"],
                "adj_pair_f1": pair_f1(base["pair_set"], deg["pair_set"]),
                "adj_consistency": (deg["adj_touch3d"] / deg["adj_pairs"]
                                    if deg["adj_pairs"] else None),
                "base_adj_pairs": base["adj_pairs"],
                "base_adj_consistency": base["adj_consistency"],
            })
        records[(kind, param)] = recs
    return case, baseline, records


CONDITIONS = ([("drop", r) for r in DROP_RATES] +
              [("dup", r) for r in DUP_RATES] +
              [("warp", s) for s in WARP_STRENGTHS])


def main():
    os.makedirs("results", exist_ok=True)
    cases = sorted(d for d in os.listdir(VR_DIR)
                   if os.path.isdir(os.path.join(VR_DIR, d))
                   and os.path.exists(os.path.join(VR_DIR, f"_recon_{d}.nii.gz")))
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else min(16, len(cases))
    print(f"{len(cases)} cases, {n_workers} workers", flush=True)

    all_records = {(k, v): [] for k, v in CONDITIONS}
    baselines = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(process_case, c): c for c in cases}
        for i, fut in enumerate(as_completed(futures)):
            case, baseline, records = fut.result()
            baselines[case] = baseline
            for key, recs in records.items():
                all_records[key].extend(recs)
            print(f"[{i + 1}/{len(cases)}] {case} done "
                  f"(baseline anchors: {sorted(baseline['anchors'])})",
                  flush=True)

    # 汇总：baseline（rate 0）+ 各档
    base_pairs = sum(b["adj_pairs"] for b in baselines.values())
    base_touch = sum(b["adj_touch3d"] for b in baselines.values())
    summary = {
        "baseline": {
            "n_cases": len(baselines),
            "all_5_anchors_cases": sum(1 for b in baselines.values()
                                       if len(b["anchors"]) == 5),
            "mean_abs_offset": {"mean": 0.0, "sd": 0.0},
            "pct_all_anchors_within_2": 1.0,
            "anchor_loss_rate": 0.0,
            "adjacency": {"n_2d_pairs": base_pairs,
                          "consistency_3d": round(base_touch / base_pairs, 4)
                          if base_pairs else None,
                          "delta_vs_baseline": {"mean": 0.0, "sd": 0.0},
                          "pair_set_f1_vs_baseline": {"mean": 1.0, "sd": 0.0}},
        },
        "conditions": {f"{k}_{v}": summarize(recs)
                       for (k, v), recs in all_records.items()},
    }
    out = {
        "assumptions": [
            "No re-segmentation: degradation is applied geometrically along z "
            "on the existing video-reconstruction mask stacks (GPU/TS rerun "
            "infeasible). Frame loss/duplication/variable-speed scrolling act "
            "on the voxel sequence exactly as slice deletion/duplication/"
            "non-uniform resampling, so mask-stack z-degradation is the "
            "geometric equivalent.",
            "Affine is kept unchanged after degradation, mimicking the real "
            "situation where the pipeline still reads the stack as a uniform "
            "3 mm pseudo-volume.",
            "Offsets are measured in original slice-index units via orig_map "
            "(degraded slice z' -> original position orig_map[z']).",
            "Volume data is not used by any metric (geometry-only analysis); "
            "only masks are transformed.",
        ],
        "config": {"n_seeds": N_SEEDS, "drop_rates": DROP_RATES,
                   "dup_rates": DUP_RATES, "warp_strengths": WARP_STRENGTHS},
        "baselines": baselines,
        "records": {f"{k}_{v}": recs for (k, v), recs in all_records.items()},
        "summary": summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"saved {OUT_JSON}")

    make_figure(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def make_figure(summary):
    """三联折线图：丢帧 / 重复帧 / 变速滚动，各画两条指标曲线。"""
    base_adj = summary["baseline"]["adjacency"]["consistency_3d"]
    panels = [("drop", [0.0] + DROP_RATES, "Frame drop rate"),
              ("dup", [0.0] + DUP_RATES, "Frame duplication rate"),
              ("warp", [0.0] + WARP_STRENGTHS, "Scroll speed variability")]
    titles = ["Random frame drop", "Random frame duplication",
              "Variable-speed scrolling"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, (kind, xs, xlabel), title in zip(axes, panels, titles):
        y_off, y_adj, y_f1 = [1.0], [base_adj], [1.0]
        for x in xs[1:]:
            s = summary["conditions"][f"{kind}_{x}"]
            y_off.append(s["pct_all_anchors_within_2"])
            y_adj.append(s["adjacency"]["consistency_3d"])
            y_f1.append(s["adjacency"]["pair_set_f1_vs_baseline"]["mean"])
        ax.plot(xs, y_off, "o-", color="#4c72b0",
                label="All 5 anchors within ±2 slices")
        ax.plot(xs, y_adj, "s--", color="#dd8452",
                label="2D adjacency 3D-consistency")
        ax.plot(xs, y_f1, "^:", color="#55a868",
                label="Adjacency pair-set F1 vs baseline")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=10)
        if kind == "warp":
            ax.set_xticks(xs)
            ax.set_xticklabels(["0\n(baseline)", "±30%", "±60%"], fontsize=10)
    axes[0].set_ylabel("Proportion", fontsize=12)
    axes[-1].legend(fontsize=9, loc="lower left")
    fig.suptitle("Sensitivity of key-slice selection and adjacency to "
                 "pseudo-volume degradation (n=20 cases, 5 seeds)",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"saved {OUT_FIG}")


if __name__ == "__main__":
    main()
