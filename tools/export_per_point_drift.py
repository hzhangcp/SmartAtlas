"""逐点 drift 导出 + CDF 图（论文图 #5）。

复用 tools/reeval_b1.py 已写回缓存的 b1_eval（同一套 silver 掩码重算逻辑，
drift 未封顶、出图外为 inf），对 gpt-4o-mini / gpt-4o 两组导出 CSV 并画 CDF。
用法：PYTHONPATH=. .venv/bin/python tools/export_per_point_drift.py
输出：data/mvp_batch/<组>/per_point_drift.csv、paper_figs/fig_drift_cdf.png
"""

import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = ["gpt-4o-mini", "gpt-4o"]
CAP = 522.0  # 与 smartatlas/evaluate.summarize_b1 一致：约 369x369 实际评测网格对角线
OUT_FIG = "paper_figs/fig_drift_cdf.png"


def export_group(group: str) -> list[dict]:
    rows = []
    for fp in sorted(glob.glob(f"data/mvp_batch/{group}/*_B1.json")):
        case = os.path.basename(fp).replace("_B1.json", "")
        data = json.load(open(fp))
        for sl in data["slices"]:
            for e in sl.get("b1_eval") or []:
                drift = e.get("drift_voxels")
                drift_f = e.get("drift_voxels_yflip")
                out = bool(e.get("matched")) and not e.get("point_in_mask") and (
                    drift is None or math.isinf(drift))
                out_f = bool(e.get("matched")) and not e.get("point_in_mask_yflip") and (
                    drift_f is None or math.isinf(drift_f))
                rows.append({
                    "case": case, "slice": sl["slice"], "name": e["name"],
                    "x": e.get("point", [None, None])[0],
                    "y": e.get("point", [None, None])[1],
                    "matched": e.get("matched", False),
                    "point_in_mask": e.get("point_in_mask"),
                    "drift_voxels": "" if (drift is None or math.isinf(drift)) else drift,
                    "out_of_image": out,
                    "point_in_mask_yflip": e.get("point_in_mask_yflip"),
                    "drift_voxels_yflip": "" if (drift_f is None or math.isinf(drift_f)) else drift_f,
                    "out_of_image_yflip": out_f,
                })
    out_csv = f"data/mvp_batch/{group}/per_point_drift.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{out_csv}: {len(rows)} points")
    return rows


def main():
    series = {}
    for g in GROUPS:
        rows = export_group(g)
        matched = [r for r in rows if r["matched"]]
        n_out = sum(1 for r in matched if r["out_of_image"])
        # CDF 计入命中点（drift=0），仅排除出图外（坐标越界、距离无定义）
        vals = [0.0 if r["point_in_mask"] else float(r["drift_voxels"])
                for r in matched if not r["out_of_image"]]
        series[g] = (np.sort(np.array(vals)), len(matched), n_out)
        for t in (5, 10, 20, 50):
            frac = (series[g][0] <= t).mean()
            print(f"{g}: drift<={t} vx: {frac*100:.1f}%")
        print(f"{g}: matched={len(matched)} out_of_image={n_out} "
              f"({n_out/len(matched)*100:.1f}%) median(all finite)="
              f"{np.median(series[g][0]):.1f} max={series[g][0].max():.1f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"gpt-4o-mini": "#4c72b0", "gpt-4o": "#dd8452"}
    for g in GROUPS:
        vals, n_matched, n_out = series[g]
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        ax.step(np.concatenate([[0], vals]), np.concatenate([[0], cdf]),
                where="post", color=colors[g], lw=2,
                label=f"{g} (n={n_matched}, {n_out/n_matched*100:.1f}% out-of-image)")
    ax.axvline(CAP, color="#888", ls="--", lw=1.2)
    ax.text(CAP - 6, 0.55, f"cap = {CAP:.0f} voxels\n(image diagonal)", ha="right",
            fontsize=9, color="#555")
    ax.set_xlim(0, CAP * 1.03)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Voxel drift to nearest silver mask (top-left origin)")
    ax.set_ylabel("Cumulative fraction of points")
    ax.set_title("CDF of per-point localization drift (B1)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    os.makedirs("paper_figs", exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"{OUT_FIG} saved")


if __name__ == "__main__":
    main()
