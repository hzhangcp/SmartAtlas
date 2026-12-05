"""用本体修正后的逐点结果重建 Fig.3 CDF；不修改原始缓存。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.a_b1_ontology import ARMS, evaluate_arm

OUT = Path("results/a_b1_cdf_ontology.json")
FIG = Path("paper1/figs/fig_drift_cdf.png")
CAP = 522.0


def main():
    result = {"arms": {}}
    for config in ARMS[:2]:
        name = config[0]
        print("recomputing", name, flush=True)
        result["arms"][name] = evaluate_arm(*config)
    OUT.write_text(json.dumps(result, ensure_ascii=False) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"volume_gpt4omini": "#4c72b0", "volume_gpt4o": "#dd8452"}
    labels = {"volume_gpt4omini": "gpt-4o-mini", "volume_gpt4o": "gpt-4o"}
    for name, values in result["arms"].items():
        cdf = np.sort(np.asarray(values["cdf_values"], dtype=float))
        n = values["protocol"]["n_annotations"]
        n_out = n - len(cdf)
        ax.step(np.concatenate([[0], cdf]), np.concatenate([[0], np.arange(1, len(cdf) + 1) / len(cdf)]),
                where="post", color=colors[name], lw=2,
                label=f"{labels[name]} (n={n}, {100*n_out/n:.1f}% out-of-image)")
    ax.axvline(CAP, color="#888", ls="--", lw=1.2)
    ax.text(CAP - 6, 0.55, f"cap = {CAP:.0f} voxels\n(image diagonal)", ha="right", fontsize=9, color="#555")
    ax.set_xlim(0, CAP * 1.03)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Voxel drift to nearest silver mask (top-left origin)")
    ax.set_ylabel("Cumulative fraction of points")
    ax.set_title("CDF of per-point localization drift (B1, ontology-corrected)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=300)
    plt.close(fig)
    print(f"saved {FIG}")


if __name__ == "__main__":
    main()
