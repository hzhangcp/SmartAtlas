"""用修复后的 render_labeled_slice（大标签防重叠 + 页边行距）重渲 S5 gallery 的
10 个已选病例（名单取自 gallery_index.csv，不重新筛选）。"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.slice_render import render_labeled_slice
from smartatlas.vocab import CANONICAL

OUT = "paper1/supplement/assets"
FONT_SIZE = 34

cases = [r["case"] for r in csv.DictReader(open(f"{OUT}/gallery_index.csv"))]
labels = {k: k.replace("_", " ") for k in CANONICAL}
for case in cases:
    vol_path, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    ct, masks, affine = load_case(vol_path, mask_dir, "rg")
    slices = select_key_slices(masks, affine)
    assert len(slices) == 5 and all("+" not in s["anchor"] for s in slices)
    fig, axes = plt.subplots(1, 5, figsize=(5 * 4.6, 4.9))
    for ax, s in zip(axes, slices):
        z = s["slice"]
        ms = {n: m[:, :, z] for n, m in masks.items()}
        rgb = render_labeled_slice(ct[:, :, z], ms, labels, "lung",
                                   font_size=FONT_SIZE, rotate_radiological=True)
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(s["anchor"].replace("_", " "), fontsize=17)
    fig.suptitle(case, fontsize=20, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, f"gallery_case_{case}.png"), dpi=300)
    plt.close(fig)
    print(f"rerendered {case}")

imgs = [np.array(Image.open(os.path.join(OUT, f"gallery_case_{c}.png")))
        for c in cases]
h = min(im.shape[0] for im in imgs)
overview = np.concatenate([im[:h] for im in imgs], axis=0)
Image.fromarray(overview).save(os.path.join(OUT, "gallery_overview.png"))
print("overview", overview.shape)
