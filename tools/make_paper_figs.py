"""论文四图提质重绘（矢量 PDF + 300dpi PNG，统一视觉规范）。

统一规范：无衬线 8pt、Okabe-Ito 色板、(a)(b)(c) 子图标签、线宽 0.8-1.2pt、
打印尺寸 figsize（单栏 3.5in / 通栏 7.16in）。所有数字从缓存/CSV 读取。

用法：cd <project-root> && PYTHONPATH=. .venv/bin/python tools/make_paper_figs.py
输出：paper1/figs/fig2_drift.{pdf,png} fig_frame_drop.{pdf,png}
      fig4_dice_degradation.{pdf,png} fig5_judge.{pdf,png} fig_judge_dist.{pdf,png}
"""

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

OUT = "paper1/figs"

# Okabe-Ito 色盲友好色板
OI = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
      "#0072B2", "#D55E00", "#CC79A7"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42,   # TrueType 嵌入，保证出版端可编辑
    "ps.fonttype": 42,
})


def _save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{stem}.pdf")
    fig.savefig(f"{OUT}/{stem}.png", dpi=300)
    plt.close(fig)
    print(f"saved {OUT}/{stem}.pdf/.png")


def _panel_label(ax, letter):
    ax.text(-0.04, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left")


# ---------------- Fig 2：MLLM 定位失败案例（带局部放大 inset） ----------------

def fig2_drift_v2():
    """与 fig2_drift() 相同的真实选例逻辑（B1 缓存漂移 Top-6），
    每个案例加 120x120 px 局部放大 inset（放大框 + 连线指示）。"""
    from smartatlas.atlas_pipeline import load_case, radgenome_paths
    from smartatlas.slice_render import render_slice

    best = []
    for fp in sorted(glob.glob("data/mvp_batch/gpt-4o-mini/*_B1.json"))[:60]:
        case = os.path.basename(fp).replace("_B1.json", "")
        rec = json.load(open(fp))
        for sl in rec["slices"]:
            for e in sl.get("b1_eval", []):
                if e.get("matched") and not e.get("point_in_mask"):
                    d = e.get("drift_voxels")
                    if d and not np.isinf(d):
                        best.append((d, case, sl["slice"], e))
    best.sort(key=lambda t: -t[0])
    # 上行 3 个极端漂移 + 下行 3 个中位水平漂移，避免读者高估误差的视觉显著性
    med = float(np.median([b[0] for b in best]))
    picks = best[:3] + sorted(best, key=lambda t: abs(t[0] - med))[:3]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.0))
    cache = {}
    half = 60  # inset 窗口半宽（120x120 px）
    for i, (ax, (d, case, z, e)) in enumerate(zip(axes.flat, picks)):
        if case not in cache:
            vol, mdir = radgenome_paths("data/RadGenome/dataset", case)
            cache[case] = load_case(vol, mdir, "rg")
        ct, masks, _ = cache[case]
        z = int(z)
        name = e["candidates"][0]
        mask2d = masks[name][:, :, z]
        rgb = render_slice(ct[:, :, z], {name: mask2d}, "lung",
                           True, rotate_radiological=True)
        # 与 render_slice 内部相同的 rot90 CCW + fliplr 变换后的点坐标
        H, W = ct[:, :, z].shape
        x, y = e["point"]
        pr, pc = W - 1 - x, H - 1 - y          # 渲染图中预测点 (row, col)
        mask_rot = np.fliplr(np.rot90(mask2d, 1))

        ax.imshow(rgb)
        if 0 <= pc < rgb.shape[1] and 0 <= pr < rgb.shape[0]:
            ax.plot(pc, pr, "x", color="white", markersize=10,
                    markeredgewidth=2.5)
            ax.plot(pc, pr, "x", color=OI[3], markersize=7,
                    markeredgewidth=1.4)
        ax.axis("off")
        ax.set_title(f"({'abcdef'[i]}) {name.replace('_', ' ')}\n"
                     f"{case} z{z}, drift {d:.0f} vx",
                     fontsize=8, pad=3, loc="left")

        # inset：覆盖预测点与距其最近的掩码像素（漂移两端），窗口自适应
        # （最小 120x120 px，漂移 >120 vx 时放大窗口以同时容下两点）
        if mask_rot.any():
            ys, xs = np.nonzero(mask_rot)
            dists = np.hypot(ys - pr, xs - pc)
            j = int(np.argmin(dists))
            cr, cc = (pr + ys[j]) / 2, (pc + xs[j]) / 2
            h = max(half, 0.72 * float(dists[j]))
        else:
            cr, cc, h = pr, pc, float(half)
        h = int(min(h, 200))
        r0 = int(np.clip(cr - h, 0, rgb.shape[0] - 2 * h))
        c0 = int(np.clip(cc - h, 0, rgb.shape[1] - 2 * h))
        r1, c1 = r0 + 2 * h, c0 + 2 * h
        # inset 放在离裁剪中心最远的角，避免遮挡
        loc = {True: {True: 3, False: 4}, False: {True: 2, False: 1}}[
            cr > rgb.shape[0] / 2][cc > rgb.shape[1] / 2]
        axins = inset_axes(ax, width="42%", height="42%", loc=loc,
                           borderpad=0.4)
        axins.imshow(rgb[r0:r1, c0:c1],
                     extent=(c0, c1, r1, r0), interpolation="nearest")
        axins.contour(mask_rot, levels=[0.5], colors=["white"],
                      linewidths=0.6)
        axins.plot(pc, pr, "x", color=OI[3], markersize=6,
                   markeredgewidth=1.4)
        axins.set_xlim(c0, c1)
        axins.set_ylim(r1, r0)
        axins.set_xticks([]); axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_linewidth(0.8)
        ax.indicate_inset_zoom(axins, edgecolor=OI[5], lw=0.9, alpha=0.95)
    fig.suptitle("B1 failure cases: MLLM predicted points (yellow ×) vs silver "
                 "mask contour — (a–c) largest drifts, (d–f) median-level",
                 fontsize=9, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "fig2_drift")


# ---------------- Fig 5：丢帧敏感性（通栏横排三面板） ----------------

def fig_frame_drop_v2():
    """横排三面板：(a) frame drops (b) duplicate frames (c) speed warp。
    每面板两条线：五锚点偏移 ≤2 层比例 + 邻接对集合 F1。
    2D-3D 一致率在各档均饱和于 1.0（见 results/frame_drop.json），不画。"""
    s = json.load(open("results/frame_drop.json"))
    base_f1 = s["summary"]["baseline"]["adjacency"]["pair_set_f1_vs_baseline"]
    panels = [("drop", [0.0, 0.05, 0.10, 0.20], "frame drop rate"),
              ("dup", [0.0, 0.05, 0.10, 0.20], "frame duplication rate"),
              ("warp", [0.0, 0.3, 0.6], "scroll speed variability")]
    titles = ["Frame drops", "Duplicate frames", "Speed warp"]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), sharey=True)
    for i, (ax, (kind, xs, xlabel), title) in enumerate(
            zip(axes, panels, titles)):
        y_off, y_f1 = [1.0], [base_f1["mean"]]
        for xv in xs[1:]:
            c = s["summary"]["conditions"][f"{kind}_{xv}"]
            y_off.append(c["pct_all_anchors_within_2"])
            y_f1.append(c["adjacency"]["pair_set_f1_vs_baseline"]["mean"])
        ax.plot(xs, y_off, "o-", color=OI[4],
                label="all 5 anchors within ±2 slices")
        ax.plot(xs, y_f1, "s--", color=OI[5],
                label="adjacency pair-set F1 vs baseline")
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=3)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, lw=0.6)
        ax.tick_params(width=0.8)
        _panel_label(ax, "abc"[i])
        if kind == "warp":
            ax.set_xticks(xs)
            ax.set_xticklabels(["0\n(baseline)", "±30%", "±60%"])
    axes[0].set_ylabel("proportion")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.01), frameon=False, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    _save(fig, "fig_frame_drop")


# ---------------- Fig 4：Dice 退化（横向条形图，矢量重绘） ----------------

def fig4_dice_degradation_v2():
    """原生容积 vs 视频重建逐结构 Dice。数据同 tools/make_figures.py。
    原生 100 例汇总表缺的结构只画视频侧（不补零，避免误读）。"""
    native = {r["case"]: r for r in csv.DictReader(
        open("data/ts_infer/_dice_summary.csv"))}
    video = list(csv.DictReader(open("data/ts_video_recon/_dice_summary.csv")))
    structs = [k for k in video[0] if k not in ("case", "mean_dice")]

    nv = {s: np.mean([float(r[s]) for r in native.values() if r.get(s)])
          for s in structs if any(r.get(s) for r in native.values())}
    vv = {s: np.mean([float(r[s]) for r in video if r.get(s)]) for s in structs}
    order = sorted(structs, key=lambda s: -(vv.get(s) or 0))

    fig, ax = plt.subplots(figsize=(7.16, 5.6))
    y = np.arange(len(order))
    h = 0.38
    n_vals = [nv.get(s, np.nan) for s in order]   # 缺失 -> 不画
    v_vals = [vv[s] for s in order]
    ax.barh(y + h / 2, n_vals, h, label="native volume (n=100)", color=OI[4])
    ax.barh(y - h / 2, v_vals, h,
            label="video reconstruction (n=20)", color=OI[0])
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Dice")
    ax.tick_params(width=0.8)
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.3, lw=0.6)
    fig.tight_layout()
    _save(fig, "fig4_dice_degradation")


# ---------------- Fig 6：judge 评分（分组条形图，矢量重绘） ----------------

JUDGE_GROUPS = [("v1", "data/mvp_batch/gpt-4o-mini/judge/_judge_summary.json"),
                ("v2", "data/mvp_batch/gpt-4o-mini-v2/judge/_judge_summary.json"),
                ("v3", "data/mvp_batch/gpt-4o-mini-v3/judge/_judge_summary.json"),
                ("v3*\n(gpt-4o judge)",
                 "data/mvp_batch/gpt-4o-mini-v3/judge-gpt-4o/_judge_summary.json")]
DIMS = ["accuracy", "completeness", "teaching_quality"]


def fig5_judge_v2():
    """裁判评分：v1/v2/v3 × 三维度 + gpt-4o 交叉裁判（单栏宽分组条形图）。"""
    data = []
    for _, p in JUDGE_GROUPS:
        s = json.load(open(p))
        data.append([s[d]["pct_ge4"] * 100 for d in DIMS])
    data = np.array(data)
    labels = [l for l, _ in JUDGE_GROUPS]

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    x = np.arange(len(labels))
    w = 0.26
    for i, d in enumerate(DIMS):
        ax.bar(x + (i - 1) * w, data[:, i], w,
               label=d.replace("_", " "), color=OI[[0, 1, 2][i]])
        for xi, v in zip(x + (i - 1) * w, data[:, i]):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% slices scored ≥4")
    ax.set_ylim(0, 112)
    ax.tick_params(width=0.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, handlelength=1.0, columnspacing=0.9, borderaxespad=0.1)
    ax.grid(axis="y", alpha=0.3, lw=0.6)
    fig.tight_layout()
    _save(fig, "fig5_judge")


# ---------------- 附录 D：judge 1-5 分完整分布（矢量重绘） ----------------

SCORE_COLORS = {1: OI[5], 2: OI[0], 3: OI[3], 4: OI[1], 5: OI[4]}


def fig_judge_dist_v2():
    """judge 评分 1-5 堆叠分布，三联子图（通栏）。数据同 make_fig_judge_dist.py。"""
    groups = [(l, p.replace("/_judge_summary.json", ""))
              for l, p in JUDGE_GROUPS]
    all_counts = []
    for _, jd in groups:
        counts = {d: np.zeros(5, dtype=int) for d in DIMS}
        n = 0
        for fp in sorted(glob.glob(os.path.join(jd, "*_judge.json"))):
            data = json.load(open(fp))
            for sl in data["slices"]:
                r = sl["judge"]["result"]
                for d in DIMS:
                    counts[d][int(r[d]) - 1] += 1
                n += 1
        counts["n"] = n
        all_counts.append(counts)

    labels = [l for l, _ in groups]  # 保留 \n 两行标签，避免旋转长标签断裂堆叠
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharey=True)
    for i, (ax, dim) in enumerate(zip(axes, DIMS)):
        bottom = np.zeros(len(labels))
        for sc in range(1, 6):
            frac = np.array([c[dim][sc - 1] / c["n"] * 100
                             for c in all_counts])
            ax.bar(x, frac, 0.6, bottom=bottom, color=SCORE_COLORS[sc],
                   edgecolor="white", linewidth=0.5)
            for xi, (f, b) in enumerate(zip(frac, bottom)):
                if f >= 8:
                    ax.text(xi, b + f / 2, f"{f:.0f}", ha="center",
                            va="center", fontsize=7,
                            color="black" if sc in (2, 3) else "white")
            bottom += frac
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, fontsize=7)
        ax.set_title(dim.replace("_", " "), pad=3)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3, lw=0.6)
        ax.tick_params(width=0.8)
        _panel_label(ax, "abc"[i])
    axes[0].set_ylabel("% of judged slices")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=SCORE_COLORS[sc])
               for sc in range(1, 6)]
    fig.legend(handles, [f"score {sc}" for sc in range(1, 6)], ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "fig_judge_dist")
    for (l, _), c in zip(groups, all_counts):
        parts = {d: c[d][:2].sum() / c["n"] * 100 for d in DIMS}
        print(f"{l} (n={c['n']}): score 1-2 % = "
              + ", ".join(f"{d} {v:.1f}%" for d, v in parts.items()))


if __name__ == "__main__":
    fig2_drift_v2()
    fig_frame_drop_v2()
    fig4_dice_degradation_v2()
    fig5_judge_v2()
    fig_judge_dist_v2()
