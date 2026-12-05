"""Gemini 坐标约定校正后的患者聚类区间；只读重算，不调用 API。"""
import json
from pathlib import Path

import numpy as np

from smartatlas.evaluate import eval_b1_slice
from tools.a_b1_ontology import masks_for
from tools.a_patient_cluster_stats import patient_map
from tools.reeval_b1_rescale import rescale_structures

OUT = Path("results/a_b1_gemini_patient_ci.json")
SEED = 42
N_BOOT = 10_000


def main():
    per_case = {}
    for path in sorted(Path("data/mvp_batch/gemini-pro").glob("valid_*_B1R.json")):
        case = path.name.removesuffix("_B1R.json")
        data = json.loads(path.read_text())
        masks = masks_for(case, data, True)
        n = hits = 0
        for item in data["slices"]:
            z = int(item["slice"])
            mask_slices = {name: m[:, :, z] for name, m in masks.items()}
            h, w = next(iter(mask_slices.values())).shape[:2]
            structures = rescale_structures(
                item["llm"]["result"]["structures"], w, h)
            rows = eval_b1_slice(structures, mask_slices)
            n += sum(bool(row.get("matched")) for row in rows)
            hits += sum(bool(row.get("matched") and row.get("point_in_mask"))
                        for row in rows)
        per_case[case] = {"n_matched": n, "n_in_mask": hits}
    pmap = patient_map(sorted(per_case))
    patients = sorted(pmap)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        sampled_patients = rng.choice(patients, len(patients), replace=True)
        sampled = [case for patient in sampled_patients for case in pmap[patient]]
        n = sum(per_case[case]["n_matched"] for case in sampled)
        k = sum(per_case[case]["n_in_mask"] for case in sampled)
        boot.append(k / n)
    n = sum(row["n_matched"] for row in per_case.values())
    k = sum(row["n_in_mask"] for row in per_case.values())
    result = {
        "experiment": "Gemini convention-corrected selective point-in-mask patient CI",
        "no_api_calls": True,
        "n_volumes": len(per_case),
        "n_patients": len(patients),
        "n_matched": n,
        "n_in_mask": k,
        "precision": k / n,
        "patient_cluster_ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
        "per_case": per_case,
        "note": "Diagnostic convention correction; models select targets, so this is not fixed-target recall or a complete localization ranking.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
