"""Supplementary S5：端到端图谱 gallery（主测试集 300 例中选 8–10 例 × 五层面）。

筛选：用 select_key_slices 所需的少数结构掩码（trachea/heart/SVC/头臂静脉/aorta）
轻量预筛五锚点齐全（无合并 "+"）；再对候选全量 load_case（rg 银标准），
按该层平均非空结构数（结构丰富度）排序取前 N 例。
渲染：深色卡片版式 render_atlas_card（英文缩写标签 + 全称 footer，
rotate_radiological=True，lung 窗），每例 3+2 网格 + 病例名标签条 ->
assets/gallery_case_<case>.png（300dpi）；总览 assets/gallery_overview.png；
索引 assets/gallery_index.csv。每张卡片跑 check_atlas_layout 版式自检并输出。

用法：PYTHONPATH=. .venv/bin/python tools/make_supplement_gallery.py
"""

import csv
import glob
import os

import nibabel as nib
import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.slice_render import check_atlas_layout
from smartatlas.vocab import mask_name
from tools.make_figures import _atlas_card, _case_strip, _compose_cards

OUT = "paper1/supplement/assets"
N_CASES = 10
# select_key_slices 依赖的最小结构集（对应 ANCHOR_DEFINITIONS 的五个锚点）
SELECT_STRUCTS = ["trachea", "heart", "superior_vena_cava", "aorta",
                  "brachiocephalic_vein_left", "brachiocephalic_vein_right"]


def light_masks(mask_dir: str) -> dict:
    """只加载锚点选择所需的结构掩码（不含容积），供快速预筛。"""
    masks = {}
    for canonical in SELECT_STRUCTS:
        name = mask_name(canonical, "rg")
        p = os.path.join(mask_dir, f"{name}.nii.gz")
        if os.path.exists(p):
            m = nib.load(p).get_fdata() > 0.5
            if m.any():
                masks[canonical] = m
    return masks


def main():
    import sys
    os.makedirs(OUT, exist_ok=True)
    if "--reuse" in sys.argv:
        # 快速重渲：沿用已有 gallery_case_*.png 的病例名单，跳过预筛
        prelim_cases = sorted(
            os.path.basename(p).replace("gallery_case_", "").replace(".png", "")
            for p in glob.glob(os.path.join(OUT, "gallery_case_*.png")))
        print(f"reusing {len(prelim_cases)} existing cases")
        candidates = prelim_cases
    else:
        cases = sorted(os.path.basename(p).replace("_B1.json", "")
                       for p in glob.glob("data/mvp_batch/gpt-4o-mini/valid_*_B1.json"))
        print(f"main batch cases: {len(cases)}")

        # 第一轮：轻量掩码预筛五锚点齐全
        prelim = []
        for i, case in enumerate(cases):
            vol_path, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
            if not os.path.isdir(mask_dir):
                continue
            masks = light_masks(mask_dir)
            if len(masks) < 3:
                continue
            affine = nib.load(vol_path).affine
            slices = select_key_slices(masks, affine)
            anchors = [s["anchor"] for s in slices]
            if len(slices) == 5 and all("+" not in a for a in anchors):
                # 结构丰富度代理：掩码目录中可映射到规范名的文件数
                n_files = sum(1 for f in os.listdir(mask_dir)
                              if f.endswith(".nii.gz"))
                prelim.append((case, n_files))
            if (i + 1) % 50 == 0:
                print(f"  prescan {i + 1}/{len(cases)}, full-anchor so far: {len(prelim)}")
        print(f"five-anchor cases: {len(prelim)}")
        # 按掩码文件数降序，取前 25 个候选进入全量核验
        prelim.sort(key=lambda t: -t[1])
        candidates = [c for c, _ in prelim[:25]]

    # 第二轮：全量加载（银标准掩码），核验锚点并统计真实结构丰富度
    picked = []
    for case in candidates:
        vol_path, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
        ct, masks, affine = load_case(vol_path, mask_dir, "rg")
        slices = select_key_slices(masks, affine)
        anchors = [s["anchor"] for s in slices]
        if len(slices) != 5 or any("+" in a for a in anchors):
            print(f"  {case}: anchors incomplete on silver masks, skip {anchors}")
            continue
        # 丰富度：五个关键层面上非空结构的总数
        richness = sum(
            sum(1 for m in masks.values() if m[:, :, s["slice"]].any())
            for s in slices)
        picked.append({"case": case, "ct": ct, "masks": masks, "affine": affine,
                       "slices": slices, "richness": richness})
        print(f"  {case}: anchors ok, richness={richness}")
    picked.sort(key=lambda p: -p["richness"])
    picked = picked[:N_CASES]
    print("final picked:", [(p["case"], p["richness"]) for p in picked])

    # 渲染：每例 3+2 卡片网格（深色版式）+ 病例名标签条
    rows = []
    for p in picked:
        case, ct, masks, slices = p["case"], p["ct"], p["masks"], p["slices"]
        cards = []
        for s in slices:
            z = s["slice"]
            ms = {n: m[:, :, z] for n, m in masks.items()}
            info = {}
            card = _atlas_card(ct[:, :, z], ms, s["anchor"], chip_font=40,
                               window="lung", rotate_radiological=True,
                               collect=info)
            for w in check_atlas_layout(info, card.shape[1], card.shape[0]):
                print(f"  LAYOUT-WARN {case} {s['anchor']}: {w}")
            cards.append(card)
        grid = _case_strip(_compose_cards(cards, ncols=3), f"Case {case}")
        out = os.path.join(OUT, f"gallery_case_{case}.png")
        from PIL import Image
        Image.fromarray(grid).save(out, dpi=(300, 300))
        print(f"  saved {out}")
        rows.append({"case": case,
                     **{f"slice_{s['anchor']}": s["slice"] for s in slices},
                     "anchors_complete": True})

    # 总览图：每例缩略一版（复用刚存的单例图；宽度不一则右侧补白对齐）
    from PIL import Image
    imgs = [np.array(Image.open(os.path.join(OUT, f"gallery_case_{p['case']}.png")))
            for p in picked]
    h = min(im.shape[0] for im in imgs)
    w = max(im.shape[1] for im in imgs)
    imgs = [np.pad(im[:h], ((0, 0), (0, w - im.shape[1]), (0, 0)),
                   constant_values=255) for im in imgs]
    overview = np.concatenate(imgs, axis=0)
    Image.fromarray(overview).save(os.path.join(OUT, "gallery_overview.png"))
    print(f"  saved {OUT}/gallery_overview.png {overview.shape}")

    anchor_order = [s["anchor"] for s in picked[0]["slices"]]
    with open(os.path.join(OUT, "gallery_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case"] + [f"slice_{a}" for a in anchor_order]
                   + ["anchors_complete"])
        for r in rows:
            w.writerow([r["case"]] + [r[f"slice_{a}"] for a in anchor_order]
                       + [r["anchors_complete"]])
    print(f"  saved {OUT}/gallery_index.csv")


if __name__ == "__main__":
    main()
