"""导出专家评审包：抽样层面 -> 渲染叠加图 + 图谱文字 + 打分表 CSV。

抽样策略（主动学习）：裁判低分（任一维度 <4）层面全取，高分层面等距抽样补足，
保证专家精力集中在系统最可能出错的地方——这本身就是评估框架第三层的设计。

用法：PYTHONPATH=. .venv/bin/python tools/export_expert_review.py [n_samples] [seed]
输出：data/expert_review/images/*.png + review_sheet.csv（utf-8-sig，Excel 直接打开）
"""

import csv
import glob
import json
import os
import random
import sys

import nibabel as nib

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from smartatlas.slice_render import render_labeled_slice
from smartatlas.vocab import CANONICAL

BASE = "data/RadGenome/dataset"
OUT = "data/expert_review"

# 由 main() 按命令行参数设置
B3_DIR = "data/mvp_batch/gpt-4o-mini-v3"
JUDGE_DIR = os.path.join(B3_DIR, "judge")


def collect_pool() -> list[dict]:
    """汇总所有层面的 {case, slice, judge 分数}。"""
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
    global B3_DIR, JUDGE_DIR
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    B3_DIR = sys.argv[3] if len(sys.argv) > 3 else B3_DIR
    JUDGE_DIR = os.path.join(B3_DIR, "judge")

    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    pool = collect_pool()
    sample = stratified_sample(pool, n_samples, seed)
    print(f"pool={len(pool)}, sampled={len(sample)} "
          f"(低分 {sum(1 for p in sample if p['min_score'] < 4)})")

    # 按病例分组，避免重复加载容积
    by_case = {}
    for p in sample:
        by_case.setdefault(p["case"], []).append(p)

    rows = []
    for case, items in sorted(by_case.items()):
        vol_path, mask_dir = radgenome_paths(BASE, case)
        ct, masks, _ = load_case(vol_path, mask_dir, "rg")
        with open(os.path.join(B3_DIR, f"{case}_B3.json")) as f:
            b3 = {sl["slice"]: sl for sl in json.load(f)["slices"]}
        for p in items:
            z = p["slice"]
            sl = b3.get(z)
            if not sl:
                continue
            mask_slices = {n: m[:, :, z] for n, m in masks.items()}
            labels = {n: CANONICAL[n]["zh"] for n in mask_slices if n in CANONICAL}
            rgb = render_labeled_slice(ct[:, :, z], mask_slices, labels, "lung",
                                       rotate_radiological=True)
            img_name = f"{case}_z{z:04d}.png"
            from PIL import Image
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
