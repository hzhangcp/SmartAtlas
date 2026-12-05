"""论文 A：冻结系统后的患者级独立测试。

从前 300 个开发 volume 之外、且患者不与开发集重叠的 RadGenome 病例中，
用固定种子选择 50 名患者（每人一个 volume）。系统代码/提示词/词表在选例时
记录 SHA256；评估前复核，避免测试后改规则。管线依次运行 TS 分割、实际
TS 体积通路、Gemini E5 强基线、无 LLM 模板和固定参考评价。所有阶段均可
断点续跑，原始缓存不覆盖既有开发结果。

用法：
  PYTHONPATH=. .venv/bin/python tools/a_independent_holdout.py --phase select
  PYTHONPATH=. .venv/bin/python tools/a_independent_holdout.py --phase all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from smartatlas.atlas_pipeline import load_case, radgenome_paths, select_key_slices
from smartatlas.evaluate import resolve_name
from smartatlas.slice_render import (nearest_neighbors, render_slice,
                                     slice_touching_pairs, structure_positions)
from smartatlas.vocab import CANONICAL

ROOT = Path("data/holdout_a")
MANIFEST = ROOT / "manifest.json"
DEVELOPMENT_VOLUMES = 300
N_PATIENTS = 50
SEED = 42
N_BOOT = 10_000
VOLUME_MODEL = "gpt-4o-mini"
E5_MODEL = "gemini-3.1-pro-preview"
FREEZE_FILES = [
    "smartatlas/llm.py", "smartatlas/evaluate.py", "smartatlas/vocab.py",
    "smartatlas/atlas_pipeline.py", "smartatlas/slice_render.py",
]


def patient(case: str) -> str:
    match = re.match(r"valid_(\d+)_", case)
    if not match:
        raise ValueError(case)
    return match.group(1)


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def select_holdout() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    matched = json.loads(Path("data/radgenome_valid_manifest.json").read_text())["matched"]
    development = matched[:DEVELOPMENT_VOLUMES]
    development_patients = {patient(c) for c in development}
    eligible = {}
    for case in matched[DEVELOPMENT_VOLUMES:]:
        if patient(case) in development_patients:
            continue
        vol, masks = radgenome_paths("data/RadGenome/dataset", case)
        if Path(vol).is_file() and Path(masks).is_dir():
            eligible.setdefault(patient(case), []).append(case)
    if len(eligible) < N_PATIENTS:
        raise RuntimeError(f"only {len(eligible)} eligible independent patients")
    rng = np.random.default_rng(SEED)
    chosen_patients = sorted(rng.choice(sorted(eligible), N_PATIENTS, replace=False).tolist())
    cases = [str(rng.choice(sorted(eligible[p]))) for p in chosen_patients]
    result = {
        "experiment": "A frozen patient-level independent holdout",
        "selection_before_outcomes": True,
        "selection_date": time.strftime("%Y-%m-%d"),
        "seed": SEED,
        "development_volumes": development,
        "n_development_volumes": len(development),
        "n_development_patients": len(development_patients),
        "eligible_independent_patients": len(eligible),
        "selection_rule": "Random 50 patients beyond the first 300 manifest volumes; no patient overlap; one randomly selected volume per patient.",
        "cases": cases,
        "n_volumes": len(cases),
        "n_patients": len(chosen_patients),
        "models": {"volume_narrator": VOLUME_MODEL, "e5_image_baseline": E5_MODEL,
                   "temperature": 0},
        "frozen_sha256": {p: sha256(p) for p in FREEZE_FILES},
    }
    write_json(MANIFEST, result)
    print(f"Frozen {len(cases)} volumes / {len(chosen_patients)} patients -> {MANIFEST}")
    return result


def check_freeze(manifest: dict) -> None:
    changed = [p for p in FREEZE_FILES if sha256(p) != manifest["frozen_sha256"][p]]
    if changed:
        raise RuntimeError(f"frozen files changed after case selection: {changed}")


def run_segmentation(cases: list[str]) -> None:
    from totalsegmentator.python_api import totalsegmentator
    from tools.run_ts_batch import ROI_SUBSET, fix_z_spacing

    fixed_root = ROOT / "fixed_input"
    ts_root = ROOT / "ts_infer"
    fixed_root.mkdir(parents=True, exist_ok=True)
    ts_root.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(cases, 1):
        out_dir = ts_root / case
        if (out_dir / "trachea.nii.gz").exists():
            print(f"[segment {i}/{len(cases)}] cached {case}", flush=True)
            continue
        vol, _ = radgenome_paths("data/RadGenome/dataset", case)
        fixed = fixed_root / f"{case}.nii.gz"
        if not fixed.exists():
            fix_z_spacing(vol, str(fixed))
        try:
            totalsegmentator(str(fixed), str(out_dir), roi_subset=ROI_SUBSET, quiet=True)
            print(f"[segment {i}/{len(cases)}] done {case}", flush=True)
        except Exception:
            print(f"[SEGMENT FAIL] {case}\n{traceback.format_exc()}", flush=True)


def build_reference(case: str) -> dict:
    out = ROOT / "reference" / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    _, masks, affine = load_case(vol, mask_dir, "rg", load_volume=False)
    rows = []
    for item in select_key_slices(masks, affine):
        z = int(item["slice"])
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        rows.append({"slice": z, "anchor": item["anchor"],
                     "geometry_touching_pairs": slice_touching_pairs(mask_slices),
                     "geometry_nearest": nearest_neighbors(mask_slices)})
    result = {"case": case, "slices": rows}
    write_json(out, result)
    return result


def run_volume(case: str) -> dict:
    from smartatlas.llm import AtlasLLM

    out = ROOT / "volume" / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    fixed = ROOT / "fixed_input" / f"{case}.nii.gz"
    ct, masks, affine = load_case(str(fixed), str(ROOT / "ts_infer" / case), "ts")
    llm = AtlasLLM(model=VOLUME_MODEL)
    rows = []
    for item in select_key_slices(masks, affine):
        z = int(item["slice"])
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        present = {n: p for n, p in structure_positions(mask_slices).items()
                   if p.get("present")}
        located = [{"name": n, "centroid_px": p["centroid_px"]}
                   for n, p in present.items()]
        touching = slice_touching_pairs(mask_slices)
        nearest = nearest_neighbors(mask_slices)
        rgb = render_slice(ct[:, :, z], mask_slices, "lung", True)
        result = llm.narrate_atlas(rgb, located, touching, nearest)
        rows.append({"slice": z, "anchor": item["anchor"], "llm": result,
                     "geometry_touching_pairs": touching,
                     "geometry_nearest": nearest})
    output = {"case": case, "model": VOLUME_MODEL, "slices": rows}
    write_json(out, output)
    return output


def run_e5(case: str) -> dict:
    from smartatlas.llm import GeminiLLM

    out = ROOT / "e5" / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    ref = build_reference(case)
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    ct, _, _ = load_case(vol, mask_dir, "rg")
    llm = GeminiLLM(model=E5_MODEL)
    rows = []
    for item in ref["slices"]:
        z = int(item["slice"])
        rgb = render_slice(ct[:, :, z], None, "lung", draw_contours=False,
                           rotate_radiological=True)
        result = llm.narrate_atlas_unconstrained(rgb)
        rows.append({"slice": z, "anchor": item["anchor"], "llm": result})
    output = {"case": case, "model": E5_MODEL, "slices": rows}
    write_json(out, output)
    return output


def run_template(case: str) -> dict:
    out = ROOT / "template" / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    source = json.loads((ROOT / "volume" / f"{case}.json").read_text())
    rows = []
    for item in source["slices"]:
        facts = sorted({tuple(sorted(p)) for p in item["geometry_touching_pairs"]})
        names = set(item.get("geometry_nearest", {}))
        names.update(n for p in facts for n in p)
        adjacent = {n: [] for n in sorted(names)}
        for a, b in facts:
            adjacent[a].append(b)
            adjacent[b].append(a)
        structures = []
        for name in sorted(names):
            partners = sorted(adjacent[name])
            zh = CANONICAL[name]["zh"]
            spatial = ("与" + "、".join(CANONICAL[p]["zh"] for p in partners) + "相邻。"
                       if partners else "在本层 TS 事实清单中无毗邻接触关系。")
            structures.append({"name": name, "adjacent_to": partners,
                               "spatial_note": spatial,
                               "teaching_note": f"请结合连续断层识别{zh}的位置、边界及邻近关系。"})
        rows.append({"slice": item["slice"], "anchor": item["anchor"],
                     "llm": {"meta": {"model": "deterministic-template-ts-v1"},
                             "result": {"structures": structures,
                                        "slice_summary": f"本层 TS 推理事实覆盖{len(names)}个结构。"}}})
    output = {"case": case, "slices": rows}
    write_json(out, output)
    return output


def retry(function, case: str):
    last = None
    for attempt in range(3):
        try:
            return function(case)
        except Exception as exc:
            last = exc
            print(f"[retry {attempt + 1}/3] {case}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(10 * 2 ** attempt, 60))
    raise last


def run_parallel(function, cases: list[str], workers: int, label: str) -> None:
    failures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(retry, function, case): case for case in cases}
        for i, future in enumerate(futures, 1):
            case = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures[case] = f"{type(exc).__name__}: {exc}"
            print(f"[{label} {i}/{len(cases)}] {case} failures={len(failures)}", flush=True)
    write_json(ROOT / f"_{label}_failures.json", failures)
    if failures:
        raise RuntimeError(f"{label}: {len(failures)} failed cases; rerun to resume")


def pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def resolved_pair(raw_a: str, raw_b: str) -> set:
    return {pair_key(a, b) for a in resolve_name(raw_a)
            for b in resolve_name(raw_b) if a != b}


def reference_levels(case: str) -> dict:
    data = json.loads((ROOT / "reference" / f"{case}.json").read_text())
    vol, mask_dir = radgenome_paths("data/RadGenome/dataset", case)
    _, masks, _ = load_case(vol, mask_dir, "rg", load_volume=False)
    result = {}
    for item in data["slices"]:
        z = int(item["slice"])
        structures = {n for n in CANONICAL if masks.get(n) is not None
                      and masks[n][:, :, z].any()}
        pairs = {pair_key(*p) for p in item["geometry_touching_pairs"]}
        result[item["anchor"]] = {"structures": structures, "pairs": pairs}
    return result


def prediction_levels(case: str, arm: str) -> dict:
    data = json.loads((ROOT / arm / f"{case}.json").read_text())
    result = {}
    for item in data["slices"]:
        structures = set()
        claims = {}
        for row in item["llm"]["result"].get("structures", []):
            raw_name = str(row.get("name", ""))
            structures.update(resolve_name(raw_name))
            for raw_partner in row.get("adjacent_to", []) or []:
                claims[pair_key(raw_name, str(raw_partner))] = resolved_pair(
                    raw_name, str(raw_partner))
        result[item["anchor"]] = {"structures": structures, "pairs": claims}
    return result


def counts(ref: dict, pred: dict) -> dict:
    output = {"target_structures": 0, "predicted_structures": 0,
              "covered_structures": 0, "target_pairs": 0, "predicted_pairs": 0,
              "true_positive_claims": 0, "covered_target_pairs": 0,
              "unresolved_claims": 0}
    for anchor, target in ref.items():
        estimate = pred.get(anchor, {"structures": set(), "pairs": {}})
        output["target_structures"] += len(target["structures"])
        output["target_pairs"] += len(target["pairs"])
        output["predicted_structures"] += len(estimate["structures"])
        output["covered_structures"] += len(target["structures"] & estimate["structures"])
        matched_targets = set()
        for candidates in estimate["pairs"].values():
            if not candidates:
                output["unresolved_claims"] += 1
                continue  # 主精度排除不可解析声称；另报数量，与开发集口径一致
            output["predicted_pairs"] += 1
            matched = candidates & target["pairs"]
            if matched:
                output["true_positive_claims"] += 1
                matched_targets.update(matched)
        output["covered_target_pairs"] += len(matched_targets)
    return output


def metrics(rows: list[dict]) -> dict:
    keys = list(rows[0])
    total = {k: sum(r[k] for r in rows) for k in keys}
    precision = (total["true_positive_claims"] / total["predicted_pairs"]
                 if total["predicted_pairs"] else None)
    recall = (total["covered_target_pairs"] / total["target_pairs"]
              if total["target_pairs"] else None)
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall and precision + recall else (0.0 if recall == 0 else None)
    return {"structure_recall": total["covered_structures"] / total["target_structures"],
            "relation_precision": precision, "relation_recall": recall,
            "relation_f1": f1, **total}


def macro_metrics(rows: list[dict]) -> dict:
    values = []
    for row in rows:
        m = metrics([row])
        p = m["relation_precision"] or 0.0
        r = m["relation_recall"] or 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        values.append((m["structure_recall"], p, r, f))
    arr = np.asarray(values)
    return {"structure_recall": float(arr[:, 0].mean()),
            "relation_precision": float(arr[:, 1].mean()),
            "relation_recall": float(arr[:, 2].mean()),
            "relation_f1": float(arr[:, 3].mean()),
            "relation_f1_patient_quantiles": {
                "q25": float(np.percentile(arr[:, 3], 25)),
                "median": float(np.percentile(arr[:, 3], 50)),
                "q75": float(np.percentile(arr[:, 3], 75))},
            "zero_division": "0 for patient-level macro metrics"}


def evaluate(manifest: dict) -> dict:
    check_freeze(manifest)
    cases = manifest["cases"]
    refs = {c: reference_levels(c) for c in cases}
    per_case = {}
    for arm in ("volume", "e5", "template"):
        per_case[arm] = {c: counts(refs[c], prediction_levels(c, arm)) for c in cases}
    rng = np.random.default_rng(SEED)
    result = {"experiment": manifest["experiment"], "n_volumes": len(cases),
              "n_patients": len({patient(c) for c in cases}),
              "micro_bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
              "arms": {}, "paired_volume_minus": {}}
    for arm, rows in per_case.items():
        point = metrics(list(rows.values()))
        macro = macro_metrics(list(rows.values()))
        boot = {k: [] for k in ("structure_recall", "relation_precision", "relation_recall", "relation_f1")}
        for _ in range(N_BOOT):
            sampled = rng.choice(cases, len(cases), replace=True).tolist()
            values = metrics([rows[c] for c in sampled])
            for key in boot:
                if values[key] is not None:
                    boot[key].append(values[key])
        result["arms"][arm] = {"micro": point, "patient_macro": macro,
                               "micro_ci95": {k: [float(np.percentile(v, 2.5)),
                                                   float(np.percentile(v, 97.5))]
                                              for k, v in boot.items()},
                               "per_patient_counts": rows}
    for other in ("e5", "template"):
        a, b = per_case["volume"], per_case[other]
        micro_diff = metrics(list(a.values()))["relation_f1"] - metrics(list(b.values()))["relation_f1"]
        macro_diff = macro_metrics(list(a.values()))["relation_f1"] - macro_metrics(list(b.values()))["relation_f1"]
        diffs = []
        for _ in range(N_BOOT):
            sampled = rng.choice(cases, len(cases), replace=True).tolist()
            diffs.append(metrics([a[c] for c in sampled])["relation_f1"]
                         - metrics([b[c] for c in sampled])["relation_f1"])
        result["paired_volume_minus"][other] = {
            "micro_f1_diff_pp": 100 * micro_diff,
            "micro_f1_diff_ci95_pp": [100 * float(np.percentile(diffs, q)) for q in (2.5, 97.5)],
            "patient_macro_f1_diff_pp": 100 * macro_diff}
    write_json(ROOT / "results.json", result)
    for arm, values in result["arms"].items():
        print(arm, json.dumps({"micro": values["micro"], "macro": values["patient_macro"]}), flush=True)
    print(f"written -> {ROOT / 'results.json'}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["select", "segment", "volume", "e5", "template", "evaluate", "all"], required=True)
    args = parser.parse_args()
    manifest = select_holdout()
    cases = manifest["cases"]
    check_freeze(manifest)
    if args.phase in ("segment", "all"):
        run_segmentation(cases)
    if args.phase in ("volume", "e5", "all"):
        for case in cases:
            build_reference(case)
    if args.phase in ("volume", "all"):
        run_parallel(run_volume, cases, 4, "volume")
    if args.phase in ("e5", "all"):
        run_parallel(run_e5, cases, 3, "e5")
    if args.phase in ("template", "all"):
        run_parallel(run_template, cases, 4, "template")
    if args.phase in ("evaluate", "all"):
        evaluate(manifest)


if __name__ == "__main__":
    main()
