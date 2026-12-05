"""论文图表自动生成：所有数字从缓存/CSV 读取，可复现。

用法：PYTHONPATH=. .venv/bin/python tools/make_figures.py
输出：paper_figs/fig2_drift.png fig3_atlas_panel.png fig4_dice_degradation.png
      fig5_judge.png fig1_pipeline.png
"""

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = "paper_figs"


def fig4_dice_degradation():
    """原生容积 vs 视频重建的逐结构 Dice 对比条形图。"""
    native = {r["case"]: r for r in csv.DictReader(
        open("data/ts_infer/_dice_summary.csv"))}
    video = list(csv.DictReader(open("data/ts_video_recon/_dice_summary.csv")))
    structs = [k for k in video[0] if k not in ("case", "mean_dice")]

    nv = {s: np.mean([float(r[s]) for r in native.values() if r.get(s)])
          for s in structs}
    vv = {s: np.mean([float(r[s]) for r in video if r.get(s)]) for s in structs}
    # 原生 100 例汇总表只含 10 结构核心集，缺的结构只画视频侧
    order = sorted(structs, key=lambda s: -(vv.get(s) or 0))
    # 横向分组条形图：结构名在 y 轴，最高 Dice 在顶部
    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    y = np.arange(len(order))
    h = 0.38
    v_vals = [vv[s] for s in order]
    n_vals = [nv.get(s) for s in order]
    ax.barh(y + h / 2, [v if v is not None else 0 for v in n_vals], h,
            label="Native volume (n=100)", color="#4c72b0")
    ax.barh(y - h / 2, v_vals, h,
            label="Video reconstruction (n=20)", color="#dd8452")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in order], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Dice", fontsize=13)
    ax.tick_params(axis="x", labelsize=11)
    ax.legend(fontsize=11, loc="lower right")
    ax.set_title("Segmentation degradation: native volume vs video reconstruction",
                 fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_dice_degradation.png", dpi=300)
    plt.close(fig)


def fig5_judge():
    """裁判评分：v1/v2/v3 × 三维度 + gpt-4o 交叉裁判。"""
    vers = ["v1", "v2", "v3", "v3 (gpt-4o judge)"]
    paths = ["data/mvp_batch/gpt-4o-mini/judge/_judge_summary.json",
             "data/mvp_batch/gpt-4o-mini-v2/judge/_judge_summary.json",
             "data/mvp_batch/gpt-4o-mini-v3/judge/_judge_summary.json",
             "data/mvp_batch/gpt-4o-mini-v3/judge-gpt-4o/_judge_summary.json"]
    dims = ["accuracy", "completeness", "teaching_quality"]
    data = []
    for p in paths:
        s = json.load(open(p))
        data.append([s[d]["pct_ge4"] * 100 for d in dims])
    data = np.array(data)
    x = np.arange(len(vers))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, d in enumerate(dims):
        ax.bar(x + (i - 1) * w, data[:, i], w, label=d)
    ax.set_xticks(x); ax.set_xticklabels(vers)
    ax.set_ylabel("% slices scored ≥4")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.set_title("Judge scores across narrator versions")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_judge.png", dpi=300)
    plt.close(fig)


# ---- 深色卡片式图谱（ref_img/ref_video 参考版式）共用工具 ----
# 标签用简短形式（解剖学标准缩写），卡片底部 "Key structures" 行给全称
ATLAS_SHORT = {
    "lung_upper_lobe_left": "LUL", "lung_lower_lobe_left": "LLL",
    "lung_upper_lobe_right": "RUL", "lung_middle_lobe_right": "RML",
    "lung_lower_lobe_right": "RLL",
    "trachea": "trachea", "bronchi": "bronchi", "heart": "heart",
    "aorta": "aorta", "ascending_aorta": "asc. aorta",
    "pulmonary_artery": "pulm. artery", "pulmonary_vein": "pulm. vein",
    "superior_vena_cava": "SVC", "inferior_vena_cava": "IVC",
    "esophagus": "esophagus", "spinal_cord": "spinal cord",
    "sternum": "sternum", "vertebrae": "vertebra",
    "thyroid": "thyroid", "thymus": "thymus",
    "brachiocephalic_trunk": "brachiocephalic t.",
    "common_carotid_left": "L carotid a.", "common_carotid_right": "R carotid a.",
    "subclavian_artery_left": "L subclavian a.",
    "subclavian_artery_right": "R subclavian a.",
    "brachiocephalic_vein_left": "L brachiocephalic v.",
    "brachiocephalic_vein_right": "R brachiocephalic v.",
    "atrium_left": "L atrium", "atrium_right": "R atrium",
    "ventricle_left": "L ventricle", "ventricle_right": "R ventricle",
    "main_bronchus_left": "L main bronchus", "main_bronchus_right": "R main bronchus",
}

LEVEL_DISPLAY = {
    "thoracic_inlet": "thoracic inlet", "aortic_arch": "aortic arch",
    "ap_window": "AP window", "carina": "carina", "hilum_heart": "hilum\u2013heart",
}


def _atlas_card(sl, ms, anchor, chip_font=40, window="video",
                rotate_radiological=False, collect=None, timestamp=None,
                crop_box=None, adaptive_font=True):
    """单层面卡片：简短标签 + 全称 footer。"""
    from smartatlas.slice_render import render_atlas_card
    labels = {k: v for k, v in ATLAS_SHORT.items() if k in ms}
    full = [k.replace("_", " ") for k, m in ms.items()
            if k in labels and m is not None and m.any()]
    return render_atlas_card(sl, ms, labels, window,
                             level_name=LEVEL_DISPLAY.get(
                                 anchor, anchor.replace("_", " ")),
                             footer_names=full, chip_font=chip_font,
                             rotate_radiological=rotate_radiological,
                             collect=collect, timestamp=timestamp,
                             crop_box=crop_box, adaptive_font=adaptive_font)


def _shared_crop_box(ct, zs, rotate_radiological=True, window="video"):
    """同一病例多层面的共享裁剪框（旋转后坐标系）：各层自动裁剪框的并集。

    拼版时传给 render_atlas_card(crop_box=...)，保证五张卡片 CT 区尺寸
    完全一致（否则逐层自动裁黑边导致卡片大小不一、字号观感不一致）。
    """
    from smartatlas.slice_render import WINDOWS, apply_window
    width, level = WINDOWS.get(window, (None, None))
    r0s, r1s, c0s, c1s = [], [], [], []
    for z in zs:
        arr = ct[:, :, z]
        if rotate_radiological:
            arr = np.fliplr(np.rot90(arr, 1))
        gray = (apply_window(arr, width, level) if width is not None
                else np.clip(arr, 0, 255).astype(np.uint8))
        rows = np.where((gray > 12).any(axis=1))[0]
        cols = np.where((gray > 12).any(axis=0))[0]
        if not len(rows) or not len(cols):
            continue
        m = 6
        r0s.append(max(rows[0] - m, 0))
        r1s.append(min(rows[-1] + m + 1, gray.shape[0]))
        c0s.append(max(cols[0] - m, 0))
        c1s.append(min(cols[-1] + m + 1, gray.shape[1]))
    if not r0s:
        return None
    return (min(r0s), max(r1s), min(c0s), max(c1s))


def _case_strip(grid, text):
    """病例名标签条（黑字白底，拼在网格上方）。"""
    from PIL import ImageDraw, ImageFont
    f_case = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 56)
    strip = np.zeros((96, grid.shape[1], 3), dtype=np.uint8) + 255
    sp = Image.fromarray(strip)
    ImageDraw.Draw(sp).text((40, 16), text, font=f_case, fill=(20, 20, 20))
    return np.concatenate([np.array(sp), grid], axis=0)


def _compose_cards(cards, ncols, gutter=30, bg=(255, 255, 255),
                   out=None, dpi=300):
    """卡片网格拼版：白底白缝（ref_img 网格版式），单元格内居中。"""
    n = len(cards)
    rows = (n + ncols - 1) // ncols
    cw = max(c.shape[1] for c in cards)
    ch = max(c.shape[0] for c in cards)
    W = ncols * cw + (ncols + 1) * gutter
    H = rows * ch + (rows + 1) * gutter
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:, :] = bg
    for i, c in enumerate(cards):
        r, cc = divmod(i, ncols)
        x = gutter + cc * (cw + gutter) + (cw - c.shape[1]) // 2
        # 顶部对齐（标题栏横平）；卡片高度不一由下方留白吸收，不做垂直居中
        y = gutter + r * (ch + gutter)
        canvas[y:y + c.shape[0], x:x + c.shape[1]] = c
    if out:
        Image.fromarray(canvas).save(out, dpi=(dpi, dpi))
    return canvas


def _check_orientation(ms, anchor, rotate_radiological):
    """解剖方向自检（显示坐标系，相对关系，对平移/黑边鲁棒）：
    脊髓/脊柱应在心/胸骨下方；降主动脉（carina/hilum 层）应在脊髓
    右前方（图像右、上）。返回警告列表。"""
    if not rotate_radiological:
        return []
    warns = []
    disp = {n: np.fliplr(np.rot90(m, 1)) for n, m in ms.items()
            if m is not None and m.any()}
    if not disp:
        return warns
    H, W = next(iter(disp.values())).shape

    def cent(n):
        m = disp.get(n)
        if m is None or not m.any():
            return None
        ys, xs = np.nonzero(m)
        return float(xs.mean()) / W, float(ys.mean()) / H
    post = next((cent(n) for n in ("spinal_cord", "vertebrae")
                 if cent(n)), None)
    ant = next((cent(n) for n in ("heart", "sternum") if cent(n)), None)
    if post and ant and post[1] < ant[1]:
        warns.append(f"{anchor}: posterior structure y={post[1]:.2f} above "
                     f"anterior structure y={ant[1]:.2f} (方向疑似错误)")
    if anchor in ("carina", "hilum_heart") and post:
        c = cent("aorta")
        if c and not (c[0] > post[0] and c[1] < post[1]):
            warns.append(f"{anchor}: descending aorta ({c[0]:.2f},{c[1]:.2f}) "
                         f"not right-anterior of spinal cord ({post[0]:.2f},"
                         f"{post[1]:.2f})")
    return warns


def _emphasize_red_leaders(card):
    """投稿拼版前将红色引线外扩一像素；CT 为灰度，不影响黄色定位点。"""
    from scipy import ndimage
    red = ((card[:, :, 0] > 150) & (card[:, :, 1] < 120)
           & (card[:, :, 2] < 120))
    dilated = ndimage.maximum_filter(red, size=3)
    result = card.copy()
    result[dilated] = (190, 60, 60)
    return result


def fig3_atlas_panel():
    """视频端到端 demo 五层面面板（深色卡片版式，3+2 网格，投稿用）。

    数据源：data/real_video_batch_fixed/154（2026-09-23 方向修复后的重跑）。
    修正容积为 (R,A,S) 体素布局（与 RadGenome 同约定），渲染必须开
    rotate_radiological=True 回到阅片位；旧 data/video_atlas_demo 缓存为
    修复前的帧直堆布局（自带镜像 bug，肺叶左右颠倒），不再使用。
    """
    from smartatlas.atlas_pipeline import load_case, select_key_slices

    ct, masks, affine = load_case(
        "data/real_video_batch_fixed/154/_recon_154.nii.gz",
        "data/real_video_batch_fixed/154/masks/154", "ts")
    slices = select_key_slices(masks, affine)
    # 共享裁剪框 + 关闭密度自适应字号：五张卡片尺寸/字号一致（审稿排版要求）
    box = _shared_crop_box(ct, [s["slice"] for s in slices],
                           rotate_radiological=True)
    cards = []
    for s in slices:
        z = s["slice"]
        ms = {n: m[:, :, z] for n, m in masks.items()}
        # 提高底图对比度：按 2%/98% 分位拉伸到 0-255（video 窗为直通显示）
        sl = ct[:, :, z].astype(np.float32)
        lo, hi = np.percentile(sl, 2), np.percentile(sl, 98)
        sl = np.clip((sl - lo) / max(hi - lo, 1) * 255, 0, 255)
        for w in _check_orientation(ms, s["anchor"], True):
            print(f"  ORIENT-WARN 154 {w}")
        card = _atlas_card(sl, ms, s["anchor"], chip_font=48,
                           rotate_radiological=True, crop_box=box,
                           adaptive_font=False)
        cards.append(_emphasize_red_leaders(card))
    _compose_cards(cards, ncols=3, out=f"{OUT}/fig3_atlas_panel.png")


def fig2_drift():
    """漂移可视化：取 B1 缓存中漂移最大的若干点，画在对应层面上。"""
    import nibabel as nib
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
    picks = best[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
    cache = {}
    for ax, (d, case, z, e) in zip(axes.flat, picks):
        if case not in cache:
            vol, mdir = radgenome_paths("data/RadGenome/dataset", case)
            cache[case] = load_case(vol, mdir, "rg")
        ct, masks, _ = cache[case]
        z = int(z)
        name = e["candidates"][0]
        rgb = render_slice(ct[:, :, z], {name: masks[name][:, :, z]}, "lung",
                           True, rotate_radiological=True)
        # 数组点 (x, y) 经 rot90 CCW + fliplr（H, W = 原数组形状）后的新坐标：
        # rot90 CCW: (r, c) -> (W-1-c, r)；fliplr: (r, c) -> (r, H-1-c)
        # 合并：new_r = W-1-x，new_c = H-1-y（注意 c=x，r=y）
        H, W = ct[:, :, z].shape
        x, y = e["point"]
        new_r, new_c = W - 1 - x, H - 1 - y
        ax.imshow(rgb)
        if 0 <= new_c < rgb.shape[1] and 0 <= new_r < rgb.shape[0]:
            # 白色粗 × 垫底描边 + 亮黄色 × 在上，灰度 CT 上醒目
            ax.plot(new_c, new_r, "x", color="white", markersize=18,
                    markeredgewidth=5)
            ax.plot(new_c, new_r, "x", color="#ffe600", markersize=13,
                    markeredgewidth=2.5)
        ax.set_title(f"{case} z{z} «{e['candidates'][0]}» drift {d:.0f} vx",
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("B1: MLLM predicted points (yellow ×) vs silver mask contour",
                 y=0.98)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_drift.png", dpi=300)
    plt.close(fig)


def fig1_pipeline():
    """流程框图（matplotlib 绘制，两行蛇形布局，单栏宽下字号等效 ≥8pt）。"""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.axis("off")
    # 主干：CT/video → frame stacking → segmentation → geometry engine
    #       → LLM narration → atlas；第二行从右向左回流
    boxes = ["CT volume\nor video", "Frame\nstacking", "Segmentation",
             "Geometry\nengine", "LLM\nnarration", "Atlas +\nevaluation"]
    colors = ["#e8f0fe"] * 2 + ["#fce8e6"] + ["#e6f4ea"] * 2 + ["#fef7e0"]
    bw, bh = 0.27, 0.28
    xs = [0.03, 0.36, 0.69]
    y_top, y_bot = 0.60, 0.14
    # (box_index, x, y)：上行左→右 0-2，下行右→左 3-5
    pos = [(0, xs[0], y_top), (1, xs[1], y_top), (2, xs[2], y_top),
           (3, xs[2], y_bot), (4, xs[1], y_bot), (5, xs[0], y_bot)]
    for i, x, y in pos:
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fc=colors[i], ec="#333"))
        ax.text(x + bw / 2, y + bh / 2, boxes[i], ha="center", va="center",
                fontsize=14)
    # 上行箭头（向右）
    for x in (xs[0], xs[1]):
        ax.annotate("", xy=(x + bw + 0.058, y_top + bh / 2),
                    xytext=(x + bw + 0.002, y_top + bh / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.8))
    # 右上 → 右下（向下）
    cx = xs[2] + bw / 2
    ax.annotate("", xy=(cx, y_bot + bh + 0.002), xytext=(cx, y_top - 0.002),
                arrowprops=dict(arrowstyle="->", lw=1.8))
    # 下行箭头（向左）
    for x in (xs[2], xs[1]):
        ax.annotate("", xy=(x - 0.002, y_bot + bh / 2),
                    xytext=(x - 0.058, y_bot + bh / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_pipeline.png", dpi=300)
    plt.close(fig)


def _mono_cjk_font():
    """提取 Noto Sans Mono CJK SC（ttc 内子字体）为 ttf 并注册到 matplotlib。

    matplotlib 只能读取 ttc 的第一个 face，而 JSON 旁白片段含中文，
    需要等宽 + CJK 覆盖的字体（NotoSansCJK-Regular.ttc 中的 Mono SC face）。
    """
    import tempfile
    from fontTools.ttLib import TTCollection
    from matplotlib import font_manager

    cache = os.path.join(tempfile.gettempdir(), "NotoSansMonoCJKSC-fig.ttf")
    if not os.path.exists(cache):
        for f in TTCollection(
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").fonts:
            if f["name"].getDebugName(4) == "Noto Sans Mono CJK SC":
                f.save(cache)
                break
    font_manager.fontManager.addfont(cache)
    return "Noto Sans Mono CJK SC"


def fig1_pipeline_v2(out_dir="paper_figs"):
    """Fig 1 重制：五阶段流水线，全部用真实工件（valid_1000_a_1 第 55 层，carina）。

    (a) 原始 CT 层（肺窗，无轮廓）
    (b) TotalSegmentator 掩码轮廓叠加（data/ts_infer/valid_1000_a_1）
    (c) geometry_touching_pairs / geometry_nearest 真实 JSON 片段
        （data/mvp_batch/gpt-4o-mini-tsmask/valid_1000_a_1_B3.json）
    (d) render_atlas_card 深色卡片标注图（与 Fig. 7 同版式）
    (e) llm.result 真实旁白 JSON 片段（slice_summary + 首条 structure）
    输出矢量 PDF（位图 400dpi 嵌入）+ 300dpi PNG 预览。
    """
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch
    from smartatlas.atlas_pipeline import load_case
    from smartatlas.slice_render import render_slice

    OI_BLUE = "#0072B2"  # Okabe-Ito
    matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType 嵌入（出版要求）
    CASE = "valid_1000_a_1"
    Z = 55  # carina 层：10 对真实毗邻，结构最丰富
    rec = json.load(open(f"data/mvp_batch/gpt-4o-mini-tsmask/{CASE}_B3.json"))
    srec = next(s for s in rec["slices"] if s["slice"] == Z)
    touching = srec["geometry_touching_pairs"]
    nearest = srec["geometry_nearest"]
    result = srec["llm"]["result"]

    ct, masks, _ = load_case(f"data/ts_infer/_fixed_input/{CASE}.nii.gz",
                             f"data/ts_infer/{CASE}", "ts")
    ms = {n: m[:, :, Z] for n, m in masks.items()}
    sl = ct[:, :, Z]
    rgb_in = render_slice(sl, None, "lung", draw_contours=False,
                          rotate_radiological=True)
    rgb_seg = render_slice(sl, ms, "lung", draw_contours=True,
                           rotate_radiological=True)
    # (d) 用与图集一致的深色卡片渲染（缩写标签 + 全称 footer），
    # 让流水线图直接展示成品外观
    rgb_lab = _atlas_card(sl, ms, srec["anchor"], chip_font=34,
                          window="lung", rotate_radiological=True)

    # ---- (c) geometry 真实片段（值全部取自缓存 json，仅做换行排版）----
    def pair(a, b):
        assert [a, b] in touching or [b, a] in touching
        return f' ["{a}","{b}"],'

    n_struct = len(nearest)
    geo_lines = [
        f'slice {Z} | anchor "{srec["anchor"]}"',
        '"geometry_touching_pairs":',
        pair("trachea", "esophagus"),
        pair("heart", "aorta"),
        pair("aorta", "esophagus"),
        f" ... ({len(touching)} pairs)",
        '"geometry_nearest":',
        ' {"trachea":',
        '  {"nearest":"esophagus",',
        '   "distance_voxels":1.0},',
        f" ... ({n_struct} structures)",
    ]
    assert nearest["trachea"] == {"nearest": "esophagus",
                                  "distance_voxels": 1.0}

    # ---- (e) narration 真实片段 ----
    def wrap_cjk(s: str, max_units: int) -> list[str]:
        """按终端显示宽度（CJK=2, ASCII=1）折行。"""
        lines, cur, wcur = [], "", 0
        for ch in s:
            wch = 2 if ord(ch) > 0x2E7F else 1
            if wcur + wch > max_units:
                lines.append(cur)
                cur, wcur = "", 0
            cur += ch
            wcur += wch
        lines.append(cur)
        return lines

    st = result["structures"][0]
    assert st["name"] == "lung_upper_lobe_left"
    assert st["adjacent_to"] == ["lung_lower_lobe_left", "sternum"]
    sum_wr = wrap_cjk(result["slice_summary"], 26)
    note_wr = wrap_cjk(st["spatial_note"], 26)
    nar_lines = (
        ['"slice_summary":',
         ' "' + sum_wr[0]] + sum_wr[1:-1] + [sum_wr[-1] + '",']
        + ['"structures":[{',
           ' "name":',
           f'  "{st["name"]}",',
           ' "adjacent_to":',
           f' ["{st["adjacent_to"][0]}",',
           f'  "{st["adjacent_to"][1]}"],',
           ' "spatial_note":',
           ' "' + note_wr[0]] + note_wr[1:-1] + [note_wr[-1] + '"}}]']
    )

    # ---- 排版（英寸坐标，fig 7.16 x 2.2 in）----
    FIG_W, FIG_H = 7.16, 2.20
    BOX_Y, BOX_H = 0.30, 1.50
    PAD = 0.035
    widths = [0.92, 0.92, 1.47, 1.90, 1.47]  # (c)(e) 加宽防文字溢出，(d) 相应收窄
    gap = 0.09
    xs = [0.06]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    titles = ["(a) Input", "(b) Segmentation", "(c) Geometry engine",
              "(d) Rendering", "(e) Narration"]

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
    bg.set_xlim(0, 1); bg.set_ylim(0, 1)

    def fx(x): return x / FIG_W
    def fy(y): return y / FIG_H

    for x, w in zip(xs, widths):
        bg.add_patch(FancyBboxPatch(
            (fx(x), fy(BOX_Y)), fx(w), fy(BOX_H),
            boxstyle="round,pad=0,rounding_size=0.012",
            fc="white", ec="#555555", lw=0.9))
    for i in range(4):
        x0 = xs[i] + widths[i]
        ymid = BOX_Y + BOX_H / 2
        bg.annotate("", xy=(fx(x0 + gap - 0.015), fy(ymid)),
                    xytext=(fx(x0 + 0.015), fy(ymid)),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6,
                                    color=OI_BLUE,
                                    mutation_scale=11))
    for x, w, t in zip(xs, widths, titles):
        bg.text(fx(x + w / 2), fy(BOX_Y + BOX_H + 0.055), t,
                fontsize=8, fontweight="bold", ha="center", va="bottom")
    bg.text(0.5, fy(0.09),
            "Adjacency claims in (e) are checked against geometric facts in (c).",
            fontsize=8, style="italic", ha="center", va="center")

    def img_axes(rgb, x, w):
        h_img = w * rgb.shape[0] / rgb.shape[1]
        h_img = min(h_img, BOX_H - 2 * PAD)
        w_img = h_img * rgb.shape[1] / rgb.shape[0]
        ax = fig.add_axes([fx(x + (w - w_img) / 2),
                           fy(BOX_Y + (BOX_H - h_img) / 2),
                           fx(w_img), fy(h_img)])
        ax.imshow(rgb, interpolation="nearest")
        ax.axis("off")

    img_axes(rgb_in, xs[0], widths[0])
    img_axes(rgb_seg, xs[1], widths[1])
    img_axes(rgb_lab, xs[3], widths[3])

    mono = font_manager.FontProperties(family="DejaVu Sans Mono", size=5.5)
    mono_cjk = font_manager.FontProperties(family=_mono_cjk_font(), size=5.5)

    def text_axes(lines, x, w, font, line_h=0.104, top=0.06):
        ax = fig.add_axes([fx(x), fy(BOX_Y), fx(w), fy(BOX_H)])
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        y_abs = BOX_Y + BOX_H - top  # 首行基线（英寸）
        for ln in lines:
            ax.text((PAD + 0.01) / w, (y_abs - BOX_Y) / BOX_H,
                    ln, fontproperties=font, ha="left", va="baseline")
            y_abs -= line_h

    text_axes(geo_lines, xs[2], widths[2], mono, line_h=0.104, top=0.11)
    text_axes(nar_lines, xs[4], widths[4], mono_cjk, line_h=0.090, top=0.11)

    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/fig1_pipeline_v2.pdf", dpi=400)
    fig.savefig(f"{out_dir}/fig1_pipeline_v2.png", dpi=300)
    plt.close(fig)
    print(f"fig1_pipeline_v2 ok: case={CASE} slice={Z} "
          f"({srec['anchor']}), {len(touching)} touching pairs")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig1_pipeline(); print("fig1 ok")
    fig3_atlas_panel(); print("fig3 ok")
    fig4_dice_degradation(); print("fig4 ok")
    fig5_judge(); print("fig5 ok")
    fig2_drift(); print("fig2 ok")


def fig_app_examples(n_cases=2, out="fig_app_examples.png", chip_font=40):
    """附录：视频端到端附加样例（n_cases 个病例 × 五层面，深色卡片版式）。

    从 data/ts_video_recon/ 的 20 例视频重建中挑选五个锚点层面齐全、
    且与主文 fig3（nodule 154）不同的病例。
    版式：每例 3+2 两行网格，每病例单独成图。
    方向：ts_video_recon 数组为竖构图原始位，渲染统一开
    rotate_radiological=True（横构图、脊柱在下、画面左=患者右），
    每层面跑 _check_orientation 解剖标志自检（输出 ORIENT-WARN）。
    """
    from smartatlas.atlas_pipeline import load_case, select_key_slices

    root = "data/ts_video_recon"
    picked = []
    for case_dir in sorted(os.listdir(root)):
        mask_dir = os.path.join(root, case_dir)
        vol = os.path.join(root, f"_recon_{case_dir}.nii.gz")
        if not (os.path.isdir(mask_dir) and os.path.exists(vol)):
            continue
        ct, masks, affine = load_case(vol, mask_dir, "ts")
        slices = select_key_slices(masks, affine)
        if len(slices) == 5 and len(picked) < n_cases:
            picked.append((case_dir, ct, masks, slices))
        if len(picked) >= n_cases:
            break
    assert len(picked) == n_cases, "五层面齐全的病例不足"

    from PIL import ImageDraw, ImageFont
    f_case = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 56)
    for ci, (case, ct, masks, slices) in enumerate(picked):
        cards = []
        for s in slices:
            z = s["slice"]
            ms = {n: m[:, :, z] for n, m in masks.items()}
            sl = ct[:, :, z].astype(np.float32)
            lo, hi = np.percentile(sl, 2), np.percentile(sl, 98)
            sl = np.clip((sl - lo) / max(hi - lo, 1) * 255, 0, 255)
            for w in _check_orientation(ms, s["anchor"], True):
                print(f"  ORIENT-WARN {case} {w}")
            info = {}
            card = _atlas_card(sl, ms, s["anchor"], chip_font,
                               rotate_radiological=True, collect=info)
            from smartatlas.slice_render import check_atlas_layout
            for w in check_atlas_layout(info, card.shape[1], card.shape[0]):
                print(f"  LAYOUT-WARN {case} {s['anchor']}: {w}")
            cards.append(card)
        g = _compose_cards(cards, ncols=3)
        # 病例名标签条（黑字白底，位于该病例网格上方）
        strip = np.zeros((96, g.shape[1], 3), dtype=np.uint8) + 255
        sp = Image.fromarray(strip)
        ImageDraw.Draw(sp).text((40, 16), f"Case {case}", font=f_case,
                                fill=(20, 20, 20))
        grid = np.concatenate([np.array(sp), g], axis=0)
        # 每个病例单独存图：拼接整版会超出单页高度（正文按病例分图）
        stem = out.rsplit(".", 1)[0]
        Image.fromarray(grid).save(
            f"{OUT}/{stem}_{chr(ord('a') + ci)}.png", dpi=(300, 300))
    print("picked:", [p[0] for p in picked])


def fig_app_examples_real(cases=("191", "607"), out="fig_app_examples.png",
                          chip_font=40):
    """附录 C：公开 CT 导出视频端到端附加样例（方向修复后重跑数据）。

    病例来自 nodule 集公开 CT 导出视频（MP4_MIA 191、MP4_PRE 607），
    管线与主文 Fig. 7（case 154）完全一致；数据目录
    data/real_video_batch_fixed/<id>/（(R,A,S) 修正容积 + TS 掩码）。
    渲染统一 rotate_radiological=True，每层面跑 _check_orientation 自检。
    """
    from smartatlas.atlas_pipeline import load_case, select_key_slices

    from PIL import ImageDraw, ImageFont
    f_case = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 56)
    for ci, case in enumerate(cases):
        ct, masks, affine = load_case(
            f"data/real_video_batch_fixed/{case}/_recon_{case}.nii.gz",
            f"data/real_video_batch_fixed/{case}/masks/{case}", "ts")
        slices = select_key_slices(masks, affine)
        assert len(slices) == 5, f"{case}: 锚点层面数为 {len(slices)}"
        box = _shared_crop_box(ct, [s["slice"] for s in slices],
                               rotate_radiological=True)
        cards = []
        for s in slices:
            z = s["slice"]
            ms = {n: m[:, :, z] for n, m in masks.items()}
            sl = ct[:, :, z].astype(np.float32)
            lo, hi = np.percentile(sl, 2), np.percentile(sl, 98)
            sl = np.clip((sl - lo) / max(hi - lo, 1) * 255, 0, 255)
            for w in _check_orientation(ms, s["anchor"], True):
                print(f"  ORIENT-WARN {case} {w}")
            info = {}
            card = _atlas_card(sl, ms, s["anchor"], max(chip_font, 48),
                               rotate_radiological=True, collect=info,
                               crop_box=box, adaptive_font=False)
            from smartatlas.slice_render import check_atlas_layout
            for w in check_atlas_layout(info, card.shape[1], card.shape[0]):
                print(f"  LAYOUT-WARN {case} {s['anchor']}: {w}")
            cards.append(_emphasize_red_leaders(card))
        g = _compose_cards(cards, ncols=3)
        strip = np.zeros((96, g.shape[1], 3), dtype=np.uint8) + 255
        sp = Image.fromarray(strip)
        ImageDraw.Draw(sp).text(
            (40, 16), f"Case {case} (public CT-derived video)", font=f_case,
            fill=(20, 20, 20))
        grid = np.concatenate([np.array(sp), g], axis=0)
        stem = out.rsplit(".", 1)[0]
        Image.fromarray(grid).save(
            f"{OUT}/{stem}_{chr(ord('a') + ci)}.png", dpi=(300, 300))
    print("public CT-derived-video appendix cases:", list(cases))
