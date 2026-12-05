"""评审包 v3：重建评审表（拆分准确性、中文锚点、重测行）+ 逐页评审 PDF。

设计依据（防审稿人质疑）：
  - 人机一致性要求专家与裁判评同一构念：裁判只看文字 -> 专家拆分
    "图像标注准确性"（轮廓/标签/引线）与"文字讲解准确性"（与裁判 accuracy 对齐）
  - 评分锚点与裁判 rubric 完全一致（5=无可挑剔 ... 1=不可用）
  - 10% 重复行做重测可靠性（盲评表不标记，说明中告知）
  - 分层抽样（低裁判分过采样 50%）只影响绝对率 -> 分析时按层回权
    （见 data/expert_review/分析计划.md）

用法：PYTHONPATH=. .venv/bin/python tools/make_reader_study_v3.py
"""

import csv
import os
import random

from PIL import Image, ImageDraw, ImageFont

ANCHOR_ZH = {
    "thoracic_inlet": "胸廓入口层面", "aortic_arch": "主动脉弓层面",
    "ap_window": "主肺动脉窗层面", "carina": "气管分叉（隆突）层面",
    "hilum_heart": "肺门与四腔心层面",
}

EXPERT_COLS = [
    "专家_层面选择是否恰当(是/否)",
    "专家_图像标注准确性(1-5)",   # 轮廓/标签/引线位置 —— 裁判看不到图，此项仅供绝对质量
    "专家_文字讲解准确性(1-5)",   # 与裁判 accuracy 对齐（人机一致性用）
    "专家_完整性(1-5)",           # 与裁判 completeness 对齐
    "专家_教学适切性(1-5)",       # 与裁判 teaching_quality 对齐
    "专家_总体可用性(1-5)",       # 2026-10-06 审计W11 新增：主终点（usable>=4 加权比例）的直接逐项测量
    "专家_错误描述",
    "专家_是否可用于教学(是/否)",  # 保留为次要终点
]

FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"


def anchor_zh(s: str) -> str:
    return "＋".join(ANCHOR_ZH.get(p, p) for p in s.split("+"))


def rebuild_sheet(base: str, n_repeat: int, seed: int = 7):
    """读现有 review_sheet.csv -> 重写列结构 + 追加重复行 -> 输出主表/盲评表。"""
    path = os.path.join(base, "review_sheet.csv")
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(seed)
    repeat_idx = rng.sample(range(len(rows)), n_repeat)

    out = []
    for i, r in enumerate(rows):
        nr = {
            "行号": i + 1,
            "图片文件": r["图片文件"], "病例": r["病例"], "层号": r["层号"],
            "层面锚点": anchor_zh(r["层面锚点"]),
            "图谱文字": r["图谱文字"],
            "裁判分_准确/完整/教学": r.get("裁判分_准确/完整/教学", ""),
            "重复来源行号": "",
        }
        out.append(nr)
    for j, idx in enumerate(repeat_idx):
        nr = dict(out[idx])
        nr["行号"] = len(out) + 1
        nr["重复来源行号"] = idx + 1
        out.append(nr)

    fields = (["行号", "图片文件", "病例", "层号", "层面锚点", "图谱文字",
               "裁判分_准确/完整/教学", "重复来源行号"] + EXPERT_COLS)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, "") for k in fields})

    bfields = [c for c in fields if c not in ("裁判分_准确/完整/教学", "重复来源行号")]
    with open(os.path.join(base, "review_sheet_blinded.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=bfields)
        w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, "") for k in bfields})
    print(f"{base}: {len(rows)}+{n_repeat} 行, 表已重建")
    return out


def wrap(text: str, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        while len(para) > width:
            lines.append(para[:width])
            para = para[width:]
        lines.append(para)
    return lines


def make_pdf(base: str, rows: list[dict], pdf_name: str):
    """逐页 PDF：页码=行号，图 + 图谱文字 + 评分问题。
    页高按内容动态扩展，图谱文字全文显示（不再截断）。"""
    f_head = ImageFont.truetype(FONT, 34)
    f_text = ImageFont.truetype(FONT, 26)
    f_q = ImageFont.truetype(FONT, 27)
    PW, PH_MIN = 1240, 1754
    pages = []
    for r in rows:
        img = Image.open(os.path.join(base, "images", r["图片文件"]))
        scale = (PW - 80) / img.width
        img = img.resize((PW - 80, int(img.height * scale)))
        text_lines = wrap(r["图谱文字"], 44)
        # 页高 = 头部 + 图 + 全部文字行 + 评分区(330)
        PH = max(PH_MIN, 90 + img.height + 20 + 38 * len(text_lines) + 40 + 330)
        page = Image.new("RGB", (PW, PH), "white")
        draw = ImageDraw.Draw(page)
        draw.text((40, 25),
                  f"第 {r['行号']} 行（共 {len(rows)} 行）｜层面：{r['层面锚点']}",
                  font=f_head, fill="black")
        page.paste(img, (40, 90))
        y = 90 + img.height + 20
        for line in text_lines:
            draw.text((40, y), line, font=f_text, fill="black")
            y += 38
        y = PH - 300
        draw.line([40, y, PW - 40, y], fill="black", width=2)
        y += 18
        for q in ["层面选择是否恰当（是/否）：____",
                  "图像标注准确性（1-5）：____　　文字讲解准确性（1-5）：____",
                  "完整性（1-5）：____　　教学适切性（1-5）：____",
                  "总体可用性（1-5）：____　　可用于教学（是/否）：____",
                  "错误描述：____________________"]:
            draw.text((40, y), q, font=f_q, fill="black")
            y += 52
        pages.append(page)
    out = os.path.join(base, pdf_name)
    pages[0].save(out, save_all=True, append_images=pages[1:])
    print(f"saved {out} ({len(pages)} 页)")


def reader_info_template(base: str):
    path = os.path.join(base, "reader_info.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["读者编号", "专业方向(如:影像科/胸外科)", "年资(年)", "职称"])
        w.writerow(["R1", "", "", ""])
    print(f"saved {path}")


def main():
    for base, n_repeat, pdf in [("data/expert_review", 12, "评审页_主批次.pdf"),
                                ("data/expert_review_video", 3, "评审页_视频臂.pdf")]:
        rows = rebuild_sheet(base, n_repeat)
        make_pdf(base, rows, pdf)
        reader_info_template(base)


if __name__ == "__main__":
    main()
