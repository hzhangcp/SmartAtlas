"""导出专家评审包（视频臂）：视频重建容积 + 其 TS 掩码的 B3 输出。

与 export_expert_review.py 的区别：
  - 图像来源：滚屏视频重建的 8-bit 伪容积（window="video" 直通渲染）
  - 轮廓掩码：视频重建容积的 TS 推理掩码（即视频链路真实产物，非银标准）
  - 评审表多一列"专家_层面选择是否恰当"——覆盖关键帧选择的人评缺口

用法：PYTHONPATH=. .venv/bin/python tools/export_expert_review_video.py [n_samples] [seed]
输出：data/expert_review_video/images/*.png + review_sheet.csv（utf-8-sig）
"""

import csv
import glob
import json
import os
import random
import sys

from PIL import Image

from smartatlas.atlas_pipeline import load_case
from smartatlas.slice_render import render_labeled_slice
from smartatlas.vocab import CANONICAL

VR_DIR = "data/ts_video_recon"
B3_DIR = "data/mvp_batch/gpt-4o-mini-videomask"
JUDGE_DIR = os.path.join(B3_DIR, "judge")
OUT = "data/expert_review_video"


def collect_pool() -> list[dict]:
    pool = []
    for fp in sorted(glob.glob(os.path.join(JUDGE_DIR, "*_judge.json"))):
        with open(fp) as f:
            d = json.load(f)
        for sl in d["slices"]:
            s = sl["judge"]["result"]
            pool.append({
                "case": d["case"], "slice": sl["slice"],
                "accuracy": s["accuracy"], "completeness": s["completeness"],
                "teaching_quality": s["teaching_quality"],
                "min_score": min(s["accuracy"], s["completeness"], s["teaching_quality"]),
            })
    return pool


def stratified_sample(pool: list[dict], n: int, seed: int) -> list[dict]:
    random.seed(seed)
    low = [p for p in pool if p["min_score"] < 4]
    high = [p for p in pool if p["min_score"] >= 4]
    random.shuffle(high)
    n_low = min(len(low), n // 2)
    return low[:n_low] + high[:n - n_low]


def main():
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42

    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    pool = collect_pool()
    sample = stratified_sample(pool, n_samples, seed)
    print(f"pool={len(pool)}, sampled={len(sample)} "
          f"(低分 {sum(1 for p in sample if p['min_score'] < 4)})")

    by_case = {}
    for p in sample:
        by_case.setdefault(p["case"], []).append(p)

    rows = []
    for case, items in sorted(by_case.items()):
        recon_vol = os.path.join(VR_DIR, f"_recon_{case}.nii.gz")
        ct, masks, _ = load_case(recon_vol, os.path.join(VR_DIR, case), "ts")
        with open(os.path.join(B3_DIR, f"{case}_B3.json")) as f:
            b3 = {sl["slice"]: sl for sl in json.load(f)["slices"]}
        for p in items:
            z = p["slice"]
            sl = b3.get(z)
            if not sl:
                continue
            mask_slices = {n: m[:, :, z] for n, m in masks.items()}
            labels = {n: CANONICAL[n]["zh"] for n in mask_slices if n in CANONICAL}
            rgb = render_labeled_slice(ct[:, :, z], mask_slices, labels, "video",
                                       rotate_radiological=True)
            img_name = f"{case}_z{z:04d}.png"
            Image.fromarray(rgb).save(os.path.join(OUT, "images", img_name))

            narration = sl["llm"]["result"]
            text_lines = [f"【层面讲解】{narration['slice_summary']}"]
            for st in narration["structures"]:
                zh = CANONICAL.get(st["name"], {}).get("zh", st["name"])
                adj = "、".join(CANONICAL.get(a, {}).get("zh", a) for a in st["adjacent_to"]) or "（无接触结构）"
                text_lines.append(
                    f"【{zh}】方位：{st['spatial_note']}｜毗邻：{adj}｜教学要点：{st['teaching_note']}")
            rows.append({
                "图片文件": img_name,
                "病例": case, "层号": z,
                "层面锚点": sl.get("anchor", ""),
                "图谱文字": "\n".join(text_lines),
                "裁判分_准确/完整/教学": f"{p['accuracy']}/{p['completeness']}/{p['teaching_quality']}",
                # 专家填写列
                "专家_层面选择是否恰当(是/否)": "",
                "专家_准确性(1-5)": "", "专家_完整性(1-5)": "", "专家_教学适切性(1-5)": "",
                "专家_错误描述": "", "专家_是否可用于教学(是/否)": "",
            })

    csv_path = os.path.join(OUT, "review_sheet.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path}  ({len(rows)} 层面)")
    print(f"images in {OUT}/images/")


if __name__ == "__main__":
    main()
