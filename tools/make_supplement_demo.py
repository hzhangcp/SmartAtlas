"""Supplementary S7：演示视频 demo.mp4（v2，深色卡片版式逐帧渲染）。

版式严格复刻 style_refs/style_ref_video.mp4：全帧深色卡片（标题栏 +
底部 Level/Key-structures 栏 + 右下角时间戳），逐帧渲染 nodule set
valid_1013_a_1 全部 107 层（足侧→头侧，z 升序），到五个 canonical
锚点层时停顿 1.5s 并显示层面名，其余帧常速。

帧来源：视频重建容积 data/ts_video_recon/_recon_<case>.nii.gz + TS 掩码
（帧号 = 层号，与 data/videos/<case>.mp4 一一对应，见旧版断言）。
渲染：tools/make_figures.py::_atlas_card（window="video" + 2%/98% 分位拉伸，
与主文 Fig. 7 同口径）。编码 H.264（imageio-ffmpeg 自带 ffmpeg）。
另输出 demo_poster.png（carina 停顿帧）与 demo_contact_sheet.png
（12 帧 3×4 拼贴，版式参照 style_ref_image.png，带时间点标注）。

用法：PYTHONPATH=. .venv/bin/python tools/make_supplement_demo.py
"""

import json
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smartatlas.atlas_pipeline import load_case
from smartatlas.slice_render import check_atlas_layout
from tools.make_figures import LEVEL_DISPLAY, _atlas_card, _check_orientation

OUT = "paper1/supplement/assets"
CASE = "valid_1013_a_1"
FPS = 12
HOLD_NORMAL = 2          # 普通帧重复次数（≈6 fps 有效速度）
HOLD_KEY = 18            # 锚点层停顿 1.5s
W_OUT, H_OUT = 1920, 1080
BG = (22, 24, 26)        # 与卡片底色一致，pillarbox 无缝


def fit_height(img: np.ndarray, box_h: int, box_w: int) -> np.ndarray:
    """等比缩放至高度 box_h（不超过 box_w），居中放入 box_w×box_h 画布。"""
    h, w = img.shape[:2]
    s = min(box_h / h, box_w / w)
    r = np.array(Image.fromarray(img).resize(
        (int(w * s), int(h * s)), Image.LANCZOS))
    canvas = np.zeros((box_h, box_w, 3), dtype=np.uint8)
    canvas[:, :] = BG
    y0, x0 = (box_h - r.shape[0]) // 2, (box_w - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def main():
    os.makedirs(OUT, exist_ok=True)
    ct, masks, _ = load_case(f"data/ts_video_recon/_recon_{CASE}.nii.gz",
                             f"data/ts_video_recon/{CASE}", "ts")
    n_slices = ct.shape[2]
    narr = json.load(open(
        f"data/mvp_batch/gpt-4o-mini-videomask/{CASE}_B3.json"))
    anchors = {s["slice"]: s["anchor"] for s in narr["slices"]}
    assert len(anchors) == 5
    # 方向自检：thoracic_inlet 的 z 应大于 hilum_heart（z 升序 = 足侧→头侧）
    z_inlet = next(z for z, a in anchors.items() if a == "thoracic_inlet")
    z_hilum = next(z for z, a in anchors.items() if a == "hilum_heart")
    assert z_inlet > z_hilum, "z 升序不是足侧→头侧，需反转帧序"

    out_path = os.path.join(OUT, "demo.mp4")
    writer = imageio.get_writer(out_path, fps=FPS, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=None,
                                output_params=["-crf", "26", "-preset", "slow"])
    n_out = 0
    poster_saved = False
    warn_count = 0
    timeline = []          # (输出帧序号, z) 供拼贴图选帧
    for z in range(n_slices):
        anchor = anchors.get(z)
        ms = {n: m[:, :, z] for n, m in masks.items()}
        sl = ct[:, :, z].astype(np.float32)
        lo, hi = np.percentile(sl, 2), np.percentile(sl, 98)
        sl = np.clip((sl - lo) / max(hi - lo, 1) * 255, 0, 255)
        hold = HOLD_KEY if anchor else HOLD_NORMAL
        t_play = n_out / FPS
        for w in _check_orientation(ms, anchor or f"z{z}", True):
            print(f"  ORIENT-WARN z{z}: {w}")
        info = {}
        card = _atlas_card(sl, ms, anchor or "", chip_font=34, collect=info,
                           timestamp=f"{t_play:05.2f} s",
                           rotate_radiological=True)
        warns = check_atlas_layout(info, card.shape[1], card.shape[0])
        warn_count += len(warns)
        frame = fit_height(card, H_OUT, W_OUT)
        for k in range(hold):
            writer.append_data(frame)
            timeline.append((n_out, z))
            n_out += 1
        if anchor == "carina" and not poster_saved:
            Image.fromarray(frame).save(os.path.join(OUT, "demo_poster.png"))
            poster_saved = True
    writer.close()
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"saved {out_path}  frames={n_out}  {size_mb:.1f} MB  "
          f"duration={n_out / FPS:.1f}s  layout-warns={warn_count}")
    assert size_mb <= 20, "over 20MB"

    # 12 帧拼贴（3×4，白缝网格 + 每格时间点标注，参照 style_ref_image.png）
    picks = [timeline[int(i)] for i in
             np.linspace(0, len(timeline) - 1, 12)]
    f_cap = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 30)
    cell_w, cell_h, gutter, cap_h = 480, 560, 24, 48
    NCOLS = 4                 # 4 列 × 3 行（与 style_ref_image.png 一致）
    sheet = np.zeros((3 * (cell_h + cap_h) + 4 * gutter,
                      NCOLS * cell_w + (NCOLS + 1) * gutter, 3),
                     dtype=np.uint8) + 255
    # 重新按需渲染选中的帧（缩略），避免缓存全部输出帧
    for i, (n_frame, z) in enumerate(picks):
        anchor = anchors.get(z)
        ms = {n: m[:, :, z] for n, m in masks.items()}
        sl = ct[:, :, z].astype(np.float32)
        lo, hi = np.percentile(sl, 2), np.percentile(sl, 98)
        sl = np.clip((sl - lo) / max(hi - lo, 1) * 255, 0, 255)
        card = _atlas_card(sl, ms, anchor or "", chip_font=34,
                           timestamp=f"{n_frame / FPS:05.2f} s",
                           rotate_radiological=True)
        th = fit_height(card, cell_h, cell_w)
        r, c = divmod(i, NCOLS)
        x = gutter + c * (cell_w + gutter)
        y = gutter + r * (cell_h + cap_h + gutter)
        sheet[y:y + cell_h, x:x + cell_w] = th
        sp = Image.fromarray(sheet)
        ImageDraw.Draw(sp).text(
            (x + 6, y + cell_h + 6), f"t = {n_frame / FPS:05.2f} s",
            font=f_cap, fill=(60, 60, 60))
        sheet = np.array(sp)
    Image.fromarray(sheet).save(os.path.join(OUT, "demo_contact_sheet.png"),
                                dpi=(300, 300))
    print(f"saved {OUT}/demo_contact_sheet.png {sheet.shape}")


if __name__ == "__main__":
    main()
