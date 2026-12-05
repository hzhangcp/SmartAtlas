"""A：公开 CT 导出视频队列审计（不调用 API、不重跑分割）。

核对分发 ZIP 的实际数量、100 例本地视频的 fps/尺寸、展示例与随机 99 例的
程序完成率，以及重复帧比例/帧数与程序失败的描述性关联。
"""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.stats import mannwhitneyu

from tools.stats_tests import wilson

ZIP = Path("肺癌gpt项目/chat gpt 识别肺结节Predicting Invasiveness of Lung Adenocarcinoma from Chest CT with Few-shot Vision-Language Ternary Classification Model.zip")
DATA = Path("results/real_video_batch_n100.json")
VIDEOS = Path("data/nodule_videos")
OUT = Path("results/a_public_video_audit.json")


def stats(values):
    return {"n": len(values), "median": float(np.median(values)),
            "iqr": [float(np.percentile(values, 25)), float(np.percentile(values, 75))],
            "mean": float(np.mean(values))}


def main():
    with ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".mp4")
                 and not n.startswith("__MACOSX") and "/__MACOSX/" not in n]
        cohorts = Counter(part for n in names for part in n.split("/")
                          if part in {"MP4_MIA", "MP4_PRE", "MP4_IAC"})
    records = json.loads(DATA.read_text())["cases"]
    probe = []
    for r in records:
        path = VIDEOS / f"{r['id']}.mp4"
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        probe.append({"id": r["id"], "fps": cap.get(cv2.CAP_PROP_FPS),
                      "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                      "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
        cap.release()
    success = [r for r in records if r["failure_mode"] is None]
    failure = [r for r in records if r["failure_mode"] is not None]
    random99 = [r for r in records if r["id"] != 154]
    random_success = sum(r["failure_mode"] is None for r in random99)
    result = {
        "experiment": "A public CT-derived video source and cohort audit",
        "date": "2026-11-17",
        "source_paper": "Xu et al., npj Digital Medicine 2026;9:60; DOI 10.1038/s41746-025-02229-2",
        "source_generation": {
            "paper_n": 848, "distributed_archive_n": len(names),
            "archive_counts": dict(cohorts), "excluded_by_us": 0,
            "discrepancy_note": "The archive used contains 12 fewer videos than the paper; the reason cannot be determined from the archive.",
            "paper_methods": "one CT-derived MP4 per patient; abdominal-cervical slice order; 20 fps; W2000/L-500; 512x512",
            "conversion_script_in_archive": True,
        },
        "evaluated_cohort": {
            "n": len(records), "success": len(success), "failure": len(failure),
            "success_wilson_ci95": list(wilson(len(success), len(records))),
            "random_only": {"n": len(random99), "success": random_success,
                            "wilson_ci95": list(wilson(random_success, len(random99)))},
            "showcase_case": {"id": 154, "success": True},
            "failure_modes": dict(Counter(r["failure_mode"] for r in failure)),
            "all_local_videos_found": len(probe) == len(records),
            "unique_fps": sorted({p["fps"] for p in probe}),
            "unique_dimensions": sorted({(p["width"], p["height"]) for p in probe}),
            "frame_count_matches_cached": all(p["frames"] == r["frames"]
                                               for p, r in zip(probe, records)),
        },
        "descriptive_failure_associations": {
            "dedup_ratio_success": stats([r["dedup_ratio"] for r in success]),
            "dedup_ratio_failure": stats([r["dedup_ratio"] for r in failure]),
            "dedup_mann_whitney_p": float(mannwhitneyu(
                [r["dedup_ratio"] for r in success], [r["dedup_ratio"] for r in failure]).pvalue),
            "frames_success": stats([r["frames"] for r in success]),
            "frames_failure": stats([r["frames"] for r in failure]),
            "frames_mann_whitney_p": float(mannwhitneyu(
                [r["frames"] for r in success], [r["frames"] for r in failure]).pvalue),
            "note": "Descriptive associations only; no causal attribution and no multiplicity-adjusted confirmatory test.",
        },
        "probed_videos": probe,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "probed_videos"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
