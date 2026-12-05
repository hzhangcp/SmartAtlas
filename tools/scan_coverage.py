"""扫描 TotalSegmentator 数据集中胸部结构掩码的覆盖情况，输出 coverage.csv。

每例对 22 个胸部结构统计非零体素数（0 = 该病例未标注此结构）。
用法：PYTHONPATH=. .venv/bin/python tools/scan_coverage.py <dataset_root> <out_csv> [n_workers]
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

from smartatlas.mask_geometry import THORACIC_STRUCTURES


def scan_case(args):
    dataset_root, case = args
    seg_dir = os.path.join(dataset_root, case, "segmentations")
    row = {"case": case}
    for name in THORACIC_STRUCTURES:
        path = os.path.join(seg_dir, f"{name}.nii.gz")
        if os.path.exists(path):
            try:
                data = nib.load(path).get_fdata()
                row[name] = int(np.count_nonzero(data > 0.5))
                continue
            except Exception:
                pass
        row[name] = 0
    return row


def main():
    dataset_root, out_csv = sys.argv[1], sys.argv[2]
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    cases = sorted(
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d, "segmentations"))
    )
    print(f"scanning {len(cases)} cases with {n_workers} workers")

    with ProcessPoolExecutor(max_workers=n_workers) as ex, \
         open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case"] + THORACIC_STRUCTURES)
        writer.writeheader()
        for i, row in enumerate(ex.map(scan_case, [(dataset_root, c) for c in cases])):
            writer.writerow(row)
            if (i + 1) % 100 == 0:
                print(f"progress {i + 1}/{len(cases)}")
    print(f"saved {out_csv}")


if __name__ == "__main__":
    main()
