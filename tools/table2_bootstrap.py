"""Case-level bootstrap CIs for the Table 2 end-to-end adjacency rows (audit R5.3).

Recomputes micro adjacency precision (silver-standard 3D contact) per case from
the per-case B3 caches, then bootstraps over cases (resampling whole cases with
replacement, micro precision = sum(correct)/sum(claimed) per resample).

Rows covered:
  - end-to-end, real TS masks   (gpt-4o-mini-tsmask)    paper: 90.2% [88.3, 92.1]
  - end-to-end, video-recon masks (gpt-4o-mini-videomask) paper: 89.3% [86.2, 91.9]

Usage: PYTHONPATH=. .venv/bin/python tools/table2_bootstrap.py
Writes results/table2_bootstrap.json.
"""

import glob
import json
import os

import numpy as np

SEED = 42
N_BOOT = 10_000

ARMS = {
    "tsmask": "data/mvp_batch/gpt-4o-mini-tsmask",
    "videomask": "data/mvp_batch/gpt-4o-mini-videomask",
}


def per_case_stats(cache_dir):
    """Return list of (case, n_claimed, n_correct) from adjacency_eval_silver."""
    rows = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*_B3.json"))):
        d = json.load(open(path))
        claimed = correct = 0
        for sl in d["slices"]:
            for ev in sl.get("adjacency_eval_silver", []):
                claimed += 1
                correct += int(ev["touching_3d"])
        rows.append((d["case"], claimed, correct))
    return rows


def bootstrap_ci(rows, seed=SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    claimed = np.array([r[1] for r in rows], dtype=np.int64)
    correct = np.array([r[2] for r in rows], dtype=np.int64)
    n = len(rows)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = correct[idx].sum() / claimed[idx].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi), boots


def main():
    out = {"seed": SEED, "n_boot": N_BOOT, "unit": "case (cluster bootstrap, micro precision per resample)", "arms": {}}
    for name, cache in ARMS.items():
        rows = per_case_stats(cache)
        claimed = sum(r[1] for r in rows)
        correct = sum(r[2] for r in rows)
        micro = correct / claimed
        lo, hi, _ = bootstrap_ci(rows)
        out["arms"][name] = {
            "cache_dir": cache,
            "n_cases": len(rows),
            "n_claimed_pairs": claimed,
            "n_correct": correct,
            "micro_precision": round(micro, 6),
            "bootstrap_ci95": [round(lo, 4), round(hi, 4)],
        }
        print(f"{name}: n_cases={len(rows)} pairs={claimed} micro={micro:.4f} "
              f"CI95=[{lo:.4f}, {hi:.4f}]")
    with open("results/table2_bootstrap.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("wrote results/table2_bootstrap.json")


if __name__ == "__main__":
    main()
