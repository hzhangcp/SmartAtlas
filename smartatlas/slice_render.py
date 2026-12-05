"""CT 层面渲染：窗宽窗位 + 掩码轮廓叠加，输出 PNG 供多模态大模型输入。

设计要点：
  - 纯图像渲染，不做任何文字标注——文字标签由下游模块叠加，保证
    B1（纯 MLLM 基线）与 B3（解耦系统）看到相同的底图；
  - 轮廓用纯色细线，颜色按结构索引确定（结构名 -> 固定颜色，跨病例一致）；
  - 同时输出每个结构在该层的质心/包围盒像素坐标，供评估"像素漂移"使用。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# 常用窗设置
WINDOWS = {
    "lung": (1500, -600),
    "mediastinum": (400, 40),
}

# 结构 -> 颜色 (BGR-free, RGB)，按教学常用配色
PALETTE = [
    (255, 80, 80), (80, 255, 80), (80, 130, 255), (255, 200, 60),
    (255, 80, 255), (80, 255, 255), (255, 150, 60), (160, 100, 255),
    (120, 255, 160), (255, 120, 180), (200, 200, 80), (100, 180, 255),
]


def apply_window(volume_slice: np.ndarray, width: float, level: float) -> np.ndarray:
    """CT 值加窗并归一化到 0-255 uint8。"""
    lo, hi = level - width / 2, level + width / 2
    img = np.clip(volume_slice, lo, hi)
    return ((img - lo) / (hi - lo) * 255).astype(np.uint8)


def mask_contour(mask: np.ndarray) -> np.ndarray:
    """二值掩码的边缘轮廓（1 像素）。"""
    if not mask.any():
        return np.zeros_like(mask)
    eroded = ndimage.binary_erosion(mask)
    return mask & ~eroded


def structure_positions(mask_slices: dict[str, np.ndarray]) -> dict[str, dict]:
    """计算每个结构在该层的像素级位置参照（评估像素漂移的银标准）。

    返回 {name: {"present": bool, "centroid_px": [x, y], "bbox": [x0, y0, x1, y1],
                 "area_px": int}}，坐标为数组 (row, col) 即 (y, x) 顺序转 (x, y)。
    """
    out = {}
    for name, m in mask_slices.items():
        if not m.any():
            out[name] = {"present": False}
            continue
        ys, xs = np.nonzero(m)
        out[name] = {
            "present": True,
            "centroid_px": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area_px": int(m.sum()),
        }
    return out


def slice_touching_pairs(mask_slices: dict[str, np.ndarray]) -> list[list[str]]:
    """该层中轮廓实际接触（或相距 1 体素内）的结构对。"""
    present = [n for n, m in mask_slices.items() if m is not None and m.any()]
    pairs = []
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            if (ndimage.binary_dilation(mask_slices[a], iterations=1) & mask_slices[b]).any():
                pairs.append([a, b])
    return pairs


def nearest_neighbors(mask_slices: dict[str, np.ndarray]) -> dict[str, dict]:
    """每个结构的最近邻（按表面最小距离），供孤立结构的方位描述使用。

    返回 {name: {"nearest": 结构名, "distance_voxels": float}}；
    接触中的结构距离为 0。
    """
    present = {n: m for n, m in mask_slices.items() if m is not None and m.any()}
    out = {}
    for name, m in present.items():
        best_name, best_d = None, float("inf")
        boundary = m & ~ndimage.binary_erosion(m)
        if not boundary.any():
            boundary = m
        for other, mo in present.items():
            if other == name:
                continue
            dt = ndimage.distance_transform_edt(~mo)
            d = float(dt[boundary].min())
            if d < best_d:
                best_name, best_d = other, d
        if best_name:
            out[name] = {"nearest": best_name, "distance_voxels": round(best_d, 1)}
    return out


def render_labeled_slice(ct_slice: np.ndarray,
                         mask_slices: dict[str, np.ndarray],
                         labels: dict[str, str],
                         window: str = "lung",
                         font_size: int = 13,
                         rotate_radiological: bool = False,
                         margin_px: int | None = None) -> np.ndarray:
    """带中文标注的图谱渲染：轮廓 + 结构名标签（专家评审/最终图谱形态）。

    labels: {canonical_name: 显示名}；标签颜色与轮廓一致，带深色底框。
    标签防重叠：大结构（面积 ≥2500px）标签按锚点纵向排序后在图像区内均匀
    分布，小结构标签在左右页边栏整列紧凑堆叠（中心对齐锚点均值），整列
    平移避让大标签框；页边行数超高度时画布上下加黑边扩高。位移超过一个
    字高的标签画引线指回结构锚点（吸附到掩码上离质心最近的像素）。
    margin_px: 汇报等场景可显式指定页边栏宽度；None 保持原自适应规则。
    """
    from PIL import Image, ImageDraw, ImageFont

    rgb = render_slice(ct_slice, mask_slices, window, draw_contours=True,
                       rotate_radiological=rotate_radiological)
    # 标签锚点必须与旋转后的图像同一坐标系：render_slice 内部会旋转掩码，
    # 这里对锚点用掩码施加同样的变换，否则引线全部指错位置
    anchor_masks = mask_slices
    if rotate_radiological and mask_slices:
        anchor_masks = {n: np.fliplr(np.rot90(m, 1)) if m is not None else m
                        for n, m in mask_slices.items()}
    # 加宽画布：左右各留页边栏区域，小结构标签放栏内（不遮挡解剖），
    # 引线指回结构质心——经典图谱版式，也避免标签堆叠在图像边缘
    from PIL import Image
    h0, w0 = rgb.shape[:2]
    margin = margin_px if margin_px is not None else max(120, font_size * 9)
    canvas = np.zeros((h0, w0 + 2 * margin, 3), dtype=np.uint8)
    canvas[:, margin:margin + w0] = rgb
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", font_size)
    # 混合布局：大结构（面积 >= 2500px，如肺叶/心腔）标签放质心；
    # 小结构（血管/气道/食管等）放左右页边栏，引线指回锚点
    big, small = [], []
    for i, (name, m) in enumerate(sorted(anchor_masks.items())):
        if m is None or not m.any() or name not in labels:
            continue
        ys, xs = np.nonzero(m)
        # 锚点吸附到掩码上离质心最近的像素：C 形/新月形结构的质心可能
        # 落在掩码外（如主动脉弓），导致引线悬空指到空白处
        d2 = (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
        j = int(np.argmin(d2))
        items_entry = {
            "text": labels[name], "color": PALETTE[i % len(PALETTE)],
            "anchor": (float(xs[j]) + margin, float(ys[j])),
            "area": int(m.sum()),
        }
        (big if items_entry["area"] >= 2500 else small).append(items_entry)

    # 页边栏行数超过可用高度时，上下加黑边扩高画布（锚点同步下移），
    # 保证小标签行距 > 字高且有余量避让大标签框
    n_col = max(sum(1 for s in small if s["anchor"][0] < (w0 + 2 * margin) / 2),
                sum(1 for s in small if s["anchor"][0] >= (w0 + 2 * margin) / 2),
                1)
    need_h = (n_col + len(big)) * (font_size + 8) + font_size * 2
    if need_h > h0:
        pad = (need_h - h0 + 1) // 2
        canvas = np.concatenate(
            [np.zeros((pad, w0 + 2 * margin, 3), dtype=np.uint8), canvas,
             np.zeros((need_h - h0 - pad, w0 + 2 * margin, 3),
                      dtype=np.uint8)], axis=0)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        for it in big + small:
            it["anchor"] = (it["anchor"][0], it["anchor"][1] + pad)
    W, H = img.size
    pad_top = (H - h0) // 2  # 顶部黑边高度（无加高时为 0）

    for it in big:
        tw = draw.textlength(it["text"], font=font)
        it["tw"] = tw
        # 大标签限制在 CT 图像区内，避免伸进左右页边栏与小标签列相撞
        it["x0"] = min(max(it["anchor"][0] - tw / 2 - 2, margin + 4),
                       margin + w0 - tw - 8)
    # 大结构标签防重叠：按锚点纵向排序后在图像区（不含加高的黑边）内均匀
    # 分布，x 保持在锚点附近；位移超过一个字高时画引线指回锚点
    big.sort(key=lambda it: it["anchor"][1])
    ys_big = np.linspace(pad_top + font_size * 0.5,
                         pad_top + h0 - font_size * 1.5,
                         len(big)) if big else []
    for it, y0 in zip(big, ys_big):
        it["y0"] = min(max(y0, 0), H - font_size - 6)
    for it in big:
        ax, ay = it["anchor"]
        if abs(it["y0"] + font_size / 2 - ay) > font_size:
            draw.line([it["x0"] + it["tw"] / 2 + 2, it["y0"] + font_size / 2 + 2,
                       ax, ay], fill=it["color"], width=2)
            draw.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=it["color"])
        draw.rectangle([it["x0"], it["y0"], it["x0"] + it["tw"] + 4,
                        it["y0"] + font_size + 4], fill=(0, 0, 0))
        draw.text((it["x0"] + 2, it["y0"] + 2), it["text"], font=font,
                  fill=it["color"])
    big_boxes = [[it["x0"], it["y0"], it["x0"] + it["tw"] + 4,
                  it["y0"] + font_size + 4] for it in big]

    left_col = sorted([s for s in small if s["anchor"][0] < W / 2],
                      key=lambda s: s["anchor"][1])
    right_col = sorted([s for s in small if s["anchor"][0] >= W / 2],
                       key=lambda s: s["anchor"][1])
    for col, is_left in ((left_col, True), (right_col, False)):
        if not col:
            continue
        # 整列紧凑堆叠（行距 font+8），整列纵向中心对齐锚点均值，再整列
        # 平移避让大标签框——列内顺序保持与锚点上下一致，引线不交叉
        row = font_size + 8
        stack_h = len(col) * row
        mean_anchor = float(np.mean([s["anchor"][1] for s in col]))
        top = min(max(mean_anchor - stack_h / 2, font_size * 0.2),
                  H - font_size - 6 - stack_h)
        top = max(top, 0.0)
        xs0 = {id(it): (2 if is_left else
                        W - draw.textlength(it["text"], font=font) - 6)
               for it in col}

        def stack_collides(t0):
            for k, it in enumerate(col):
                y0 = t0 + k * row
                x0 = xs0[id(it)]
                tw = draw.textlength(it["text"], font=font)
                for bb in big_boxes:
                    if (y0 < bb[3] and y0 + font_size + 4 > bb[1]
                            and x0 < bb[2] and x0 + tw + 4 > bb[0]):
                        return True
            return False
        if stack_collides(top):
            # 上下两方向搜索最近无碰撞位置
            for d in range(4, int(H), 4):
                for t0 in (top + d, top - d):
                    t0 = min(max(t0, 0.0), H - stack_h - font_size * 0.2)
                    if not stack_collides(t0):
                        top = t0
                        break
                else:
                    continue
                break
        for k, it in enumerate(col):
            y0 = top + k * row
            tw = draw.textlength(it["text"], font=font)
            x0 = xs0[id(it)]
            box = [x0, y0, x0 + tw + 4, y0 + font_size + 4]
            # 引线：从框内缘中点指向锚点（加粗 + 端点实心圆，落点清晰可见）
            lx = x0 + tw + 4 if is_left else x0
            ly = y0 + font_size / 2 + 2
            ax, ay = it["anchor"]
            draw.line([lx, ly, ax, ay], fill=it["color"], width=2)
            draw.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=it["color"])
            draw.rectangle(box, fill=(0, 0, 0))
            draw.text((x0 + 2, y0 + 2), it["text"], font=font, fill=it["color"])
    return np.array(img)


# ---- 深色卡片式图谱版式（参考 ref_img/ref_video 风格：黑底字块 + 红色引线 +
# 黄色定位点 + 顶部标题栏 + 底部层面/结构栏） --------------------------------
ATLAS_BG = (22, 24, 26)          # 卡片底色（深炭灰）
ATLAS_CHIP_BG = (8, 8, 8)        # 标签字块底色
ATLAS_CHIP_FG = (245, 245, 245)  # 标签文字（白）
ATLAS_LEADER = (228, 40, 52)     # 引线（红）
ATLAS_DOT = (255, 202, 40)       # 定位点（黄）
ATLAS_TITLE = (245, 245, 245)    # 顶部标题（白）
ATLAS_SUB = (155, 158, 162)      # 顶部副标题（灰）
ATLAS_LEVEL = (255, 210, 55)     # 底部层面行（黄）
ATLAS_STRUCT = (185, 187, 190)   # 底部结构列表（浅灰）

_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
_SANS_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def render_atlas_card(ct_slice: np.ndarray,
                      mask_slices: dict[str, np.ndarray],
                      labels: dict[str, str],
                      window: str = "lung",
                      level_name: str = "",
                      title: str = "CT axial anatomy annotation (feet \u2192 head)",
                      subtitle: str = "image left = patient right; image right = patient left",
                      rotate_radiological: bool = False,
                      scale: int = 2,
                      chip_font: int | None = None,
                      footer_names: list[str] | None = None,
                      timestamp: str | None = None,
                      collect: dict | None = None,
                      crop_box: tuple[int, int, int, int] | None = None,
                      adaptive_font: bool = True) -> np.ndarray:
    """深色卡片式标注图谱：干净 CT 底图（无轮廓线）+ 黄色定位点 + 红色引线
    + 黑底白字标签块，顶部标题/方向栏，底部黄色层面行 + 灰色主要结构行。

    labels: {canonical_name: 显示名}；仅画出 labels 中列出的结构。
    footer_names: 底部 "Key structures" 行的全称列表（labels 为缩写时传入
        全称）；None 时用 labels 的显示名。
    timestamp: 右下角时间戳文本（仅视频帧用），None 不画。
    collect: 若非 None，填入版式诊断信息 {"chips": [...], "lines": [...],
        "dots": [...]}，供 check_atlas_layout 自检。
    crop_box: (r0, r1, c0, c1) 固定裁剪框（旋转后坐标系），给定后跳过
        内部自动裁剪——多层面拼版时传入共享裁剪框，保证各卡片尺寸一致。
    adaptive_font: 标签 >9 时整体降字号 ×0.8；拼版要求各卡片字号一致时
        应传 False。
    定位点取掩码内距变换最深点（最大内切圆圆心），保证落在结构内部。
    标签分左右两列贴在 CT 图像内缘暗区竖排（参考版图式），按锚点纵序
    排列避免引线交叉。
    """
    from PIL import Image, ImageDraw, ImageFont

    # 先旋转到展示方向，再统一裁剪四周全暗边（视频重建容积层面常有宽黑带），
    # 掩码同步裁剪，锚点坐标始终在裁剪后坐标系内计算
    arr = ct_slice
    am = mask_slices
    if rotate_radiological:
        arr = np.fliplr(np.rot90(arr, 1))
        if mask_slices:
            am = {n: np.fliplr(np.rot90(m, 1)) if m is not None else m
                  for n, m in mask_slices.items()}
    if crop_box is not None:
        # 共享裁剪框（拼版用）：直接套用并夹紧到数组范围，跳过自动裁剪
        r0, r1, c0, c1 = crop_box
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, arr.shape[0]), min(c1, arr.shape[1])
        arr = arr[r0:r1, c0:c1]
        if am:
            am = {n: (mm[r0:r1, c0:c1] if mm is not None else mm)
                  for n, mm in am.items()}
    width, level = WINDOWS.get(window, (None, None))
    gray = (apply_window(arr, width, level) if width is not None
            else np.clip(arr, 0, 255).astype(np.uint8))
    if crop_box is None:
        rows = np.where((gray > 12).any(axis=1))[0]
        cols = np.where((gray > 12).any(axis=0))[0]
        if len(rows) and len(cols):
            m = 6
            r0, r1 = max(rows[0] - m, 0), min(rows[-1] + m + 1, gray.shape[0])
            c0, c1 = max(cols[0] - m, 0), min(cols[-1] + m + 1, gray.shape[1])
            arr = arr[r0:r1, c0:c1]
            if am:
                am = {n: (mm[r0:r1, c0:c1] if mm is not None else mm)
                      for n, mm in am.items()}

    rgb = render_slice(arr, am, window, draw_contours=False,
                       rotate_radiological=False)
    anchor_masks = am
    h0, w0 = rgb.shape[:2]
    if scale != 1:
        rgb = np.array(Image.fromarray(rgb).resize(
            (w0 * scale, h0 * scale), Image.LANCZOS))
    H0, W0 = rgb.shape[:2]

    fs = chip_font or int(15 * scale)
    # 密度自适应：标签过多（纵隔大血管密集的层面）时整体降字号，
    # 减小字块覆盖面与跨列碰撞概率（拼版要求字号一致时关闭）
    n_present = sum(1 for n, m in anchor_masks.items()
                    if m is not None and m.any() and n in labels)
    if adaptive_font and n_present > 9:
        fs = int(fs * 0.8)
    f_chip = ImageFont.truetype(_SANS_BOLD, fs)
    f_title = ImageFont.truetype(_SANS_BOLD, int(fs * 1.15))
    f_sub = ImageFont.truetype(_SANS_REG, int(fs * 0.72))
    f_level = ImageFont.truetype(_SANS_BOLD, int(fs * 1.05))
    f_struct = ImageFont.truetype(_SANS_REG, int(fs * 0.78))
    pad = 3 * scale
    chip_pad_x = 3 * scale           # 字块内水平留白
    chip_h = fs + 2 * scale + 4      # 字块高度
    row_h = chip_h + 2 * scale       # 标签行距

    # 收集标签项：锚点取掩码内距变换最深点（最大内切圆圆心），保证定位点
    # 视觉上也落在结构内部（质心吸附点在 C 形/新月形结构上可能贴到边缘）
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    items = []
    for name, m in sorted(anchor_masks.items()):
        if m is None or not m.any() or name not in labels:
            continue
        j = int(np.argmax(ndimage.distance_transform_edt(m)))
        ay0, ax0 = divmod(j, m.shape[1])
        tw = probe.textlength(labels[name], font=f_chip)
        items.append({"text": labels[name], "tw": tw,
                      "anchor": (float(ax0) * scale, float(ay0) * scale)})
    if not items:
        items = []

    # 布局：页边仅留窄边，标签列放在 CT 图像内缘的暗区上（参考版图式），
    # 卡片保持竖版比例；顶部标题栏、底部层面/结构栏为深色带
    left_items = [it for it in items if it["anchor"][0] < W0 / 2]
    right_items = [it for it in items if it["anchor"][0] >= W0 / 2]
    # 列数均衡：一侧标签过多时，把离中线最近的项挪到对侧（保持纵序），
    # 避免单列标签堆满整个图像边缘
    def _rebalance(long, short):
        cand = min(long, key=lambda t: abs(t["anchor"][0] - W0 / 2))
        long.remove(cand)
        short.append(cand)
        short.sort(key=lambda t: t["anchor"][1])
    while len(left_items) - len(right_items) > 1:
        _rebalance(left_items, right_items)
    while len(right_items) - len(left_items) > 1:
        _rebalance(right_items, left_items)
    header_h = int(fs * 2.4) + 2 * pad
    W = W0 + 2 * pad
    max_tw = W - 4 * pad
    # 标题/副标题超宽自动降字号（appendix 窄卡片防截断）
    while probe.textlength(title, font=f_title) > max_tw and f_title.size > 12:
        f_title = ImageFont.truetype(_SANS_BOLD, f_title.size - 1)
    if subtitle:
        while probe.textlength(subtitle, font=f_sub) > max_tw and \
                f_sub.size > 10:
            f_sub = ImageFont.truetype(_SANS_REG, f_sub.size - 1)

    # 底部结构行预先排版：超宽先降字号，仍超宽则在逗号处折成两行
    names = footer_names if footer_names is not None else \
        [it["text"] for it in sorted(items, key=lambda t: t["text"])]
    struct_lines = []
    f_s = f_struct
    max_tw = W - 4 * pad
    if names:
        sn = sorted(names)
        line = "Key structures: " + ", ".join(sn)
        while probe.textlength(line, font=f_s) > max_tw and \
                f_s.size > int(fs * 0.55):
            f_s = ImageFont.truetype(_SANS_REG, f_s.size - 1)
        if probe.textlength(line, font=f_s) > max_tw and len(sn) > 1:
            mid = len(sn) // 2
            struct_lines = ["Key structures: " + ", ".join(sn[:mid]) + ",",
                            "  " + ", ".join(sn[mid:])]
        else:
            struct_lines = [line]
    struct_row = int(fs * 0.98)
    footer_h = int(fs * 1.5) + len(struct_lines) * struct_row + 2 * pad
    H = header_h + H0 + footer_h

    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:, :] = ATLAS_BG
    canvas[header_h:header_h + H0, pad:pad + W0] = rgb
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)

    # 顶部标题栏（左对齐）与底部层面/结构栏
    tx = pad * 2
    draw.text((tx, pad), title, font=f_title, fill=ATLAS_TITLE)
    if subtitle:
        draw.text((tx, pad + int(fs * 1.35)), subtitle, font=f_sub,
                  fill=ATLAS_SUB)
    fy = header_h + H0 + pad
    if level_name:
        draw.text((tx, fy), f"Level: {level_name}", font=f_level,
                  fill=ATLAS_LEVEL)
    for li, line in enumerate(struct_lines):
        draw.text((tx, fy + int(fs * 1.3) + li * struct_row), line,
                  font=f_s, fill=ATLAS_STRUCT)
    if timestamp:
        tw_ts = draw.textlength(timestamp, font=f_sub)
        draw.text((W - tw_ts - 2 * pad, H - int(fs * 1.0) - pad), timestamp,
                  font=f_sub, fill=ATLAS_TITLE)

    if collect is not None:
        collect.update({"chips": [], "lines": [], "dots": []})

    # 左右两列标签：贴 CT 图像左右内缘竖排，按锚点纵序，重叠向下顺推
    dot_r = max(2.5, 1.8 * scale)
    line_w = max(2, int(round(1.4 * scale)))

    def layout_col(col):
        """列内纵向布局：理想位置为锚点高度，重叠向下顺推、溢出整体上移。"""
        if not col:
            return []
        y_top = header_h + pad
        y_bot = header_h + H0 - pad - chip_h
        ys = [min(max(it["anchor"][1] + header_h - chip_h / 2, y_top), y_bot)
              for it in col]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + row_h)
        overflow = ys[-1] - y_bot
        if overflow > 0:
            ys = [y - overflow for y in ys]
            for k in range(len(ys) - 2, -1, -1):
                ys[k] = min(ys[k], ys[k + 1] - row_h)
            ys = [max(y, y_top) for y in ys]
        return ys

    left_col = sorted(left_items, key=lambda t: t["anchor"][1])
    right_col = sorted(right_items, key=lambda t: t["anchor"][1])
    ys_left, ys_right = layout_col(left_col), layout_col(right_col)

    # 跨列碰撞消解：左右字块纵向重叠且横向合计超宽时，右列整块下移
    # （底部溢出则左列上移），迭代至多 6 轮；仍冲突由 check_atlas_layout 报出
    y_top_c = header_h + pad
    y_bot_c = header_h + H0 - pad - chip_h
    for _ in range(6):
        conflict = None
        for i, (it_l, yl) in enumerate(zip(left_col, ys_left)):
            wl = it_l["tw"] + 2 * chip_pad_x
            for j, (it_r, yr) in enumerate(zip(right_col, ys_right)):
                wr = it_r["tw"] + 2 * chip_pad_x
                if (2 * pad + wl > W - 2 * pad - wr
                        and yl < yr + chip_h and yr < yl + chip_h):
                    conflict = (i, j)
                    break
            if conflict:
                break
        if not conflict:
            break
        i, j = conflict
        if ys_right[-1] < y_bot_c - row_h * 0.5:
            for k in range(j, len(ys_right)):
                ys_right[k] = min(ys_right[k] + chip_h, y_bot_c)
            for k in range(1, len(ys_right)):
                ys_right[k] = max(ys_right[k], ys_right[k - 1] + row_h)
        else:
            for k in range(i, -1, -1):
                ys_left[k] = max(ys_left[k] - chip_h, y_top_c)
            for k in range(len(ys_left) - 2, -1, -1):
                ys_left[k] = min(ys_left[k], ys_left[k + 1] - row_h)

    for col, ys_col, is_left in ((left_col, ys_left, True),
                                 (right_col, ys_right, False)):
        if not col:
            continue
        for it, y0 in zip(col, ys_col):
            chip_w = it["tw"] + 2 * chip_pad_x
            if is_left:
                x0 = 2 * pad                  # 左列贴图像左缘
                x1 = x0 + chip_w
                lx = x1
            else:
                x1 = W - 2 * pad              # 右列贴图像右缘
                x0 = x1 - chip_w
                lx = x0
            ly = y0 + chip_h / 2
            ax, ay = it["anchor"][0] + pad, it["anchor"][1] + header_h
            draw.line([lx, ly, ax, ay], fill=ATLAS_LEADER, width=line_w)
            draw.rounded_rectangle([x0, y0, x1, y0 + chip_h],
                                   radius=chip_h * 0.3, fill=ATLAS_CHIP_BG)
            draw.text((x0 + chip_pad_x, y0 + scale + 1), it["text"],
                      font=f_chip, fill=ATLAS_CHIP_FG)
            # 黄色定位点 + 红色描边（最后画，压在引线端点上）
            draw.ellipse([ax - dot_r - 1.5, ay - dot_r - 1.5,
                          ax + dot_r + 1.5, ay + dot_r + 1.5], fill=ATLAS_LEADER)
            draw.ellipse([ax - dot_r, ay - dot_r, ax + dot_r, ay + dot_r],
                         fill=ATLAS_DOT)
            if collect is not None:
                collect["chips"].append([x0, y0, x1, y0 + chip_h])
                collect["lines"].append([lx, ly, ax, ay])
                collect["dots"].append([ax, ay])
    return np.array(img)


def check_atlas_layout(collect: dict, width: int, height: int) -> list[str]:
    """卡片版式自检：返回警告列表（空 = 全部通过）。

    检查项：标签块越界、标签块两两重叠、引线交叉计数。
    用法：info = {}; card = render_atlas_card(..., collect=info)
          warns = check_atlas_layout(info, card.shape[1], card.shape[0])
    """
    import itertools
    warns = []
    chips = collect.get("chips", [])
    for i, b in enumerate(chips):
        if b[0] < 0 or b[1] < 0 or b[2] > width or b[3] > height:
            warns.append(f"chip {i} out of canvas: {b}")
    for (i, a), (j, b) in itertools.combinations(enumerate(chips), 2):
        if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
            warns.append(f"chip {i} overlaps chip {j}")

    def _cross(p1, p2, p3, p4):
        def ori(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        d1, d2 = ori(p3, p4, p1), ori(p3, p4, p2)
        d3, d4 = ori(p1, p2, p3), ori(p1, p2, p4)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    lines = collect.get("lines", [])
    n_cross = sum(1 for (_, l1), (_, l2) in
                  itertools.combinations(enumerate(lines), 2)
                  if _cross(l1[:2], l1[2:], l2[:2], l2[2:]))
    if n_cross:
        warns.append(f"{n_cross} leader-line crossing(s)")
    return warns


def render_slice(ct_slice: np.ndarray,
                 mask_slices: dict[str, np.ndarray] | None = None,
                 window: str = "lung",
                 draw_contours: bool = True,
                 rotate_radiological: bool = False) -> np.ndarray:
    """渲染单个轴位层为 RGB 图像（H, W, 3）uint8。

    ct_slice: 2D CT 值数组（HU）
    mask_slices: {结构名: 2D bool 掩码}，可为 None（纯底图，B1 基线用）
    rotate_radiological: 将数组方向旋转到标准阅片位（脊柱在下、患者右在左）。
        RadGenome 容积的轴序显示时为侧卧位，渲染展示图时开启；
        评估/坐标计算保持在数组坐标系内，不受影响。
    """
    if rotate_radiological:
        ct_slice = np.fliplr(np.rot90(ct_slice, 1))
        if mask_slices:
            mask_slices = {n: np.fliplr(np.rot90(m, 1)) if m is not None else m
                           for n, m in mask_slices.items()}
    width, level = WINDOWS.get(window, (None, None))
    if width is None:
        # "video"：输入已是 8-bit 显示灰度（视频重建容积），直通不加窗
        gray = np.clip(ct_slice, 0, 255).astype(np.uint8)
    else:
        gray = apply_window(ct_slice, width, level)
    rgb = np.stack([gray] * 3, axis=-1).copy()

    if draw_contours and mask_slices:
        for i, (name, m) in enumerate(sorted(mask_slices.items())):
            contour = mask_contour(m)
            if contour.any():
                rgb[contour] = PALETTE[i % len(PALETTE)]
    return rgb
