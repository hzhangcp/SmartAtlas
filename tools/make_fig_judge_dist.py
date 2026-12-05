"""judge 评分 1-5 完整分布堆叠条形图（论文图 #7）。

四组：v1/v2/v3（gpt-4o-mini 裁判）+ v3（gpt-4o 裁判），
accuracy / completeness / teaching_quality 三联子图。
用法：PYTHONPATH=. .venv/bin/python tools/make_fig_judge_dist.py
输出：paper_figs/fig_judge_dist.png
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [("v1", "data/mvp_batch/gpt-4o-mini/judge"),
          ("v2", "data/mvp_batch/gpt-4o-mini-v2/judge"),
          ("v3", "data/mvp_batch/gpt-4o-mini-v3/judge"),
          ("v3 (gpt-4o judge)", "data/mvp_batch/gpt-4o-mini-v3/judge-gpt-4o")]
DIMS = ["accuracy", "completeness", "teaching_quality"]
SCORE_COLORS = {1: "#c0392b", 2: "#e67e22", 3: "#f1c40f", 4: "#7fb069", 5: "#2e8b57"}
OUT_FIG = "paper_figs/fig_judge_dist.png"


def load_counts(judge_dir: str) -> dict[str, np.ndarray]:
    counts = {d: np.zeros(5, dtype=int) for d in DIMS}
    n = 0
    for fp in sorted(glob.glob(os.path.join(judge_dir, "*_judge.json"))):
        data = json.load(open(fp))
        for sl in data["slices"]:
            r = sl["judge"]["result"]
            for d in DIMS:
                counts[d][int(r[d]) - 1] += 1
            n += 1
    counts["n"] = n
    return counts


def main():
    all_counts = [load_counts(p) for _, p in GROUPS]
    labels = [l for l, _ in GROUPS]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, dim in zip(axes, DIMS):
        bottom = np.zeros(len(labels))
        for s in range(1, 6):
            frac = np.array([c[dim][s - 1] / c["n"] * 100 for c in all_counts])
            ax.bar(x, frac, 0.6, bottom=bottom, color=SCORE_COLORS[s],
                   label=f"score {s}", edgecolor="white", linewidth=0.5)
            for xi, (f, b) in enumerate(zip(frac, bottom)):
                if f >= 6:
                    ax.text(xi, b + f / 2, f"{f:.0f}", ha="center", va="center",
                            fontsize=8, color="black")
            bottom += frac
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, rotation=15)
        ax.set_title(dim.replace("_", " "), fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% of judged slices")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=SCORE_COLORS[s]) for s in range(1, 6)]
    n_str = ", ".join(f"{l}: n={c['n']}" for (l, _), c in zip(GROUPS, all_counts))
    fig.suptitle(f"Judge score distributions ({n_str})", y=0.99, fontsize=11)
    fig.legend(handles, [f"score {s}" for s in range(1, 6)], ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    os.makedirs("paper_figs", exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    # 关键读数：各组 1-2 分占比
    for (l, _), c in zip(GROUPS, all_counts):
        parts = {d: (c[d][:2].sum() / c["n"] * 100) for d in DIMS}
        print(f"{l} (n={c['n']}): score 1-2 % = "
              + ", ".join(f"{d} {v:.1f}%" for d, v in parts.items()))
    print(f"{OUT_FIG} saved")


if __name__ == "__main__":
    main()
