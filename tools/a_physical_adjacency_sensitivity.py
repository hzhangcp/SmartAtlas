"""论文 A：三维物理距离阈值下的毗邻一致性敏感性。

沿用开发 50 例的 2,323 条原始声称和 RadGenome 银标准掩码，以
1x1x3 mm 采样计算两个掩膜间的最小欧氏表面距离。阈值 0/1/2/3/5 mm
不同于既有 6-连通体素膨胀，结果仅作次要敏感性分析。无需 API。
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from smartatlas.atlas_pipeline import load_case, radgenome_paths
from tools.adjacency_sensitivity import collect_claims, wilson

OUT = Path("results/a_physical_adjacency_sensitivity.json")
THRESHOLDS = (0.0, 1.0, 2.0, 3.0, 5.0)
SPACING = (1.0, 1.0, 3.0)
SEED = 42
N_BOOT = 10_000


def process_case(payload):
    case, claims = payload
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    _, masks, _ = load_case(vol, mask_dir, "rg", load_volume=False)
    transforms = {}
    for name in {row["src"] for row in claims}:
        transforms[name] = ndimage.distance_transform_edt(
            ~masks[name], sampling=SPACING)
    rows = []
    for claim in claims:
        src, dst = claim["src"], claim["dst"]
        distance = float(transforms[src][masks[dst]].min())
        rows.append({"case": case, "distance_mm": distance,
                     "overlap": bool((masks[src] & masks[dst]).any())})
    return rows


def main():
    claims = collect_claims()
    with ProcessPoolExecutor(max_workers=8) as pool:
        nested = list(pool.map(process_case, claims.items()))
    rows = [row for case_rows in nested for row in case_rows]
    assert len(rows) == 2323
    cases = sorted(claims)
    per_case = {}
    for threshold in THRESHOLDS:
        per_case[str(threshold)] = {}
        for case in cases:
            selected = [r for r in rows if r["case"] == case]
            per_case[str(threshold)][case] = {
                "n": len(selected),
                "k": sum(r["distance_mm"] <= threshold for r in selected),
            }
    from tools.a_patient_cluster_stats import patient_map
    pmap = patient_map(cases)
    patients = sorted(pmap)
    rng = np.random.default_rng(SEED)
    result = {
        "experiment": "Secondary physical-distance adjacency sensitivity",
        "no_api_calls": True,
        "n_cases": len(cases),
        "n_patients": len(patients),
        "n_claims": len(rows),
        "spacing_mm": SPACING,
        "thresholds_mm": THRESHOLDS,
        "distance_definition": "Minimum Euclidean distance from any dst voxel to the src mask; zero denotes overlap. Symmetric, unlike one-sided 6-connected dilation.",
        "interpretation": "Mask-reference consistency under alternative geometric thresholds, not human-verified anatomical adjacency.",
        "overlap_self_check": {
            "n_overlap": sum(r["overlap"] for r in rows),
            "matches_threshold_zero": all(r["overlap"] == (r["distance_mm"] == 0) for r in rows),
        },
        "by_threshold": {},
    }
    for threshold in THRESHOLDS:
        key = str(threshold)
        counts = per_case[key]
        k = sum(row["k"] for row in counts.values())
        n = sum(row["n"] for row in counts.values())
        boot = []
        for _ in range(N_BOOT):
            sampled_patients = rng.choice(patients, len(patients), replace=True)
            sampled = [c for p in sampled_patients for c in pmap[p]]
            bk = sum(counts[c]["k"] for c in sampled)
            bn = sum(counts[c]["n"] for c in sampled)
            boot.append(bk / bn)
        lo, hi = wilson(k, n)
        result["by_threshold"][key] = {
            "n": n, "k": k, "precision": k / n,
            "wilson_ci95": [lo, hi],
            "patient_cluster_ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
            "per_case": counts,
        }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("precision", "patient_cluster_ci95")}
                      for k, v in result["by_threshold"].items()}, indent=2))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
