"""Supplementary S4：LLM 约束违规（d_llm_overclaim）失败案例 gallery。

口径说明：results/decomp_failures_detail.json 的 category 标签是旧版分类，
论文最终口径（results/stats_tests.json G 节，d_llm_overclaim n=49）= 明细中
in_engine_2d_facts == False 的记录（LLM 声称的相邻对不在该层几何事实清单）。
本脚本从其中挑选 5 个 hilum_heart 层 sternum–heart 违规（全部 ts_3d=False，
即连 TS 3D 核验也不通过的 fabricated 声称），按 tsmask 臂实际输入渲染：
底图 = data/ts_infer/_fixed_input/<case>.nii.gz 该层（肺窗，阅片位），
轮廓 = data/ts_infer/<case>/ 的 TS 推理掩码（系统实际展示给 LLM 的掩码），
层内最小间隙用 TS 掩码重算；银标准 3D 不接触用 RadGenome 掩码复核。

输出：assets/failcase_<i>.png + assets/failcase_index.csv
用法：PYTHONPATH=. .venv/bin/python tools/make_supplement_failcases.py
"""

import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.slice_render import render_slice

OUT = "paper1/supplement/assets"
FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

# 精选：decomp_failures_detail.json 中 in_engine_2d_facts=False 且 ts_3d=False
# 的 hilum_heart 层 sternum–heart 违规（d_llm_overclaim，fabricated even in TS）
PICKS = [
    ("valid_1001_a_1", 42, "hilum_heart", ("heart", "sternum")),
    ("valid_1011_a_1", 32, "hilum_heart", ("heart", "sternum")),
    ("valid_1014_a_1", 62, "hilum_heart", ("sternum", "heart")),
    ("valid_1016_a_1", 54, "hilum_heart", ("sternum", "heart")),
    ("valid_1007_a_1", 47, "hilum_heart", ("sternum", "heart")),
]

# 高亮配色：红 = pair[0]，青 = pair[1]
COLORS = [(255, 40, 40), (40, 220, 220)]


def rot(m: np.ndarray) -> np.ndarray:
    """与 render_slice(rotate_radiological=True) 一致的坐标变换。"""
    return np.fliplr(np.rot90(m, 1))


def main():
    os.makedirs(OUT, exist_ok=True)
    detail = json.load(open("results/decomp_failures_detail.json"))
    assert all(not d["in_engine_2d_facts"]
               for (c, z, _, p) in PICKS
               for d in detail
               if d["case"] == c and d["slice"] == z
               and tuple(d["pair"]) in (p, p[::-1])), "pick 口径校验失败"

    rows = []
    ts_cache, rg_cache = {}, {}
    for i, (case, z, anchor, pair) in enumerate(PICKS, start=1):
        a, b = pair
        if case not in ts_cache:
            ts_cache[case] = load_case(
                f"data/ts_infer/_fixed_input/{case}.nii.gz",
                f"data/ts_infer/{case}", "ts")
            vol_path, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
            rg_cache[case] = load_case(vol_path, mask_dir, "rg",
                                       load_volume=False)[1]
        ct, masks, _ = ts_cache[case]
        ma3, mb3 = masks[a], masks[b]
        ma, mb = ma3[:, :, z], mb3[:, :, z]
        assert ma.any() and mb.any(), f"{case} z{z}: TS mask empty"
        gap = float(ndimage.distance_transform_edt(~mb)[ma].min())
        ts_3d_touch = bool(
            (ndimage.binary_dilation(ma3, iterations=1) & mb3).any())
        assert not ts_3d_touch, f"{case} z{z}: TS 3D touching"
        # 银标准 3D 复核
        rg = rg_cache[case]
        silver_3d_touch = bool(
            (ndimage.binary_dilation(rg[a], iterations=1) & rg[b]).any()) \
            if a in rg and b in rg else None
        assert silver_3d_touch is False, f"{case}: silver 3D touching"

        rgb = render_slice(ct[:, :, z], {a: ma, b: mb}, "lung",
                           draw_contours=True, rotate_radiological=True)
        img = Image.fromarray(rgb)
        # 放大到固定宽度，保证标题文字排版空间
        W0, H0 = img.size
        s = 920 / W0
        img = img.resize((920, int(H0 * s)), Image.LANCZOS)
        # 加粗高亮轮廓（3px 边缘带，随缩放加宽），颜色与文字一致
        for m, color in ((rot(ma), COLORS[0]), (rot(mb), COLORS[1])):
            thick = m & ~ndimage.binary_erosion(m, iterations=3)
            ys, xs = np.nonzero(thick)
            px = img.load()
            r = max(1, int(s * 1.5))
            for y, x in zip(ys, xs):
                cx, cy = int(x * s), int(y * s)
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if 0 <= cx + dx < 920 and 0 <= cy + dy < img.size[1]:
                            px[cx + dx, cy + dy] = color
        # 顶部标题条：违规说明
        W, H = img.size
        img2 = Image.new("RGB", (W, H + 150), (0, 0, 0))
        img2.paste(img, (0, 150))
        draw = ImageDraw.Draw(img2)
        f1 = ImageFont.truetype(FONT, 30)
        f2 = ImageFont.truetype(FONT, 26)
        en = lambda s: s.replace("_", " ")
        draw.text((10, 8), f"{case}  slice z{z}  ({anchor.replace('_', ' ')})",
                  font=f2, fill=(220, 220, 220))
        x = 10
        for text, color in (("claimed adjacent: ", (255, 255, 255)),
                            (en(a), COLORS[0]), (" – ", (255, 255, 255)),
                            (en(b), COLORS[1]),
                            (", but masks do not touch", (255, 255, 255))):
            draw.text((x, 46), text, font=f1, fill=color)
            x += draw.textlength(text, font=f1)
        draw.text((10, 100),
                  f"gap {gap:.1f} voxels; rejected by TS-3D and silver checks",
                  font=f2, fill=(255, 220, 120))
        # 箭头：从标题条指向两结构质心（吸附到掩码上最近像素，坐标乘缩放比）
        for k, (m0, color) in enumerate(
                ((rot(ma), COLORS[0]), (rot(mb), COLORS[1]))):
            ys, xs = np.nonzero(m0)
            d2 = (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
            j = int(np.argmin(d2))
            ax_, ay_ = float(xs[j]) * s, float(ys[j]) * s + 150
            sx = W / 2 + (-W / 4 if k == 0 else W / 4)
            draw.line([sx, 142, ax_, ay_], fill=color, width=4)
            r = 8
            draw.ellipse([ax_ - r, ay_ - r, ax_ + r, ay_ + r], outline=color,
                         width=4)
        out = os.path.join(OUT, f"failcase_{i}.png")
        img2.save(out)
        print(f"saved {out}  gap={gap:.1f}vx ts_3d={ts_3d_touch} "
              f"silver_3d={silver_3d_touch}")
        rows.append({"fig": f"failcase_{i}.png", "case": case, "slice": z,
                     "anchor": anchor, "violation_pair": f"{a}-{b}",
                     "category": "d_llm_overclaim",
                     "min_gap_voxels_2d_ts": round(gap, 1),
                     "ts_3d_touching": ts_3d_touch,
                     "silver_3d_touching": silver_3d_touch})

    with open(os.path.join(OUT, "failcase_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {OUT}/failcase_index.csv")


if __name__ == "__main__":
    main()
