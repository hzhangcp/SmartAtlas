"""Post-freeze shared-reference-slice SmartAtlas arm and unique-name sensitivity.

Generation uses the same frozen CT, TS masks, rendering, prompt and gpt-4o-mini
narrator as the original volume arm, but evaluates every physical reference row.
Thus SmartAtlas and E5 see the same reference z index. No segmentation rerun or
GPU is used. Evaluation expands merged anchors exactly as the reconciled primary
analysis and never overwrites raw outputs or frozen results.

Usage:
  PYTHONPATH=. .venv/bin/python tools/a_holdout_reference_slice_arm.py --phase generate --limit 1
  PYTHONPATH=. .venv/bin/python tools/a_holdout_reference_slice_arm.py --phase generate --workers 4
  PYTHONPATH=. .venv/bin/python tools/a_holdout_reference_slice_arm.py --phase evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from smartatlas.atlas_pipeline import load_case
from smartatlas.slice_render import (
    nearest_neighbors, render_slice, slice_touching_pairs, structure_positions,
)
from tools.a_holdout_anchor_reconcile import (
    all_claim_paired, counts_with_unmatched, evaluate_scope, expand_levels,
)
from tools.a_holdout_coverage_analysis import paired_differences
from tools.a_independent_holdout import (
    MANIFEST, ROOT, VOLUME_MODEL, pair_key, prediction_levels, resolve_name,
    retry, write_json,
)

ARM = "volume_reference_slice"
OUT = ROOT / "reference_slice_arm_results.json"
COMPARE_ARMS = ("volume", ARM, "e5", "template")


def run_case(case: str) -> dict:
    from smartatlas.llm import AtlasLLM

    out = ROOT / ARM / f"{case}.json"
    if out.exists():
        return json.loads(out.read_text())
    reference = json.loads((ROOT / "reference" / f"{case}.json").read_text())
    fixed = ROOT / "fixed_input" / f"{case}.nii.gz"
    ct, masks, _ = load_case(str(fixed), str(ROOT / "ts_infer" / case), "ts")
    llm = AtlasLLM(model=VOLUME_MODEL)
    rows = []
    for item in reference["slices"]:
        z = int(item["slice"])
        mask_slices = {name: mask[:, :, z] for name, mask in masks.items()}
        present = {name: p for name, p in structure_positions(mask_slices).items()
                   if p.get("present")}
        located = [{"name": name, "centroid_px": p["centroid_px"]}
                   for name, p in present.items()]
        touching = slice_touching_pairs(mask_slices)
        nearest = nearest_neighbors(mask_slices)
        rgb = render_slice(ct[:, :, z], mask_slices, "lung", True)
        result = llm.narrate_atlas(rgb, located, touching, nearest)
        rows.append({"slice": z, "anchor": item["anchor"], "llm": result,
                     "geometry_touching_pairs": touching,
                     "geometry_nearest": nearest})
    output = {"case": case, "model": VOLUME_MODEL,
              "design": "Post-freeze shared-reference-slice arm; actual TS facts at every reference z",
              "post_freeze_sensitivity": True, "slices": rows}
    write_json(out, output)
    return output


def generate(cases: list[str], workers: int) -> None:
    failures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(retry, run_case, case): case for case in cases}
        for index, future in enumerate(futures, 1):
            case = futures[future]
            try:
                output = future.result()
                print(f"[{index}/{len(cases)}] {case}: {len(output['slices'])} slices; "
                      f"failures={len(failures)}", flush=True)
            except Exception as exc:
                failures[case] = f"{type(exc).__name__}: {exc}"
                print(f"[FAIL] {case}: {failures[case]}", flush=True)
    write_json(ROOT / "_reference_slice_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} failed cases; rerun to resume")


def reference_levels_cached(case: str) -> dict:
    """Reconstruct reference presence from cached nearest-neighbor keys.

    nearest_neighbors contains every nonempty structure whenever at least two
    structures are present. Pair endpoints are included defensively. The
    reconciled primary counts below assert exact equivalence to mask reloading.
    """
    data = json.loads((ROOT / "reference" / f"{case}.json").read_text())
    result = {}
    for item in data["slices"]:
        pairs = {pair_key(*pair) for pair in item["geometry_touching_pairs"]}
        structures = set(item.get("geometry_nearest", {}))
        structures.update(name for pair in pairs for name in pair)
        result[item["anchor"]] = {"structures": structures, "pairs": pairs}
    return result


def prediction_levels_unique(case: str, arm: str) -> dict:
    """Keep only raw names resolving to exactly one canonical class."""
    data = json.loads((ROOT / arm / f"{case}.json").read_text())
    result = {}
    for item in data["slices"]:
        structures = set()
        claims = {}
        for row in item["llm"]["result"].get("structures", []):
            raw_name = str(row.get("name", ""))
            source = resolve_name(raw_name)
            if len(source) == 1:
                structures.update(source)
            for raw_partner in row.get("adjacent_to", []) or []:
                raw_partner = str(raw_partner)
                target = resolve_name(raw_partner)
                candidates = (set() if len(source) != 1 or len(target) != 1 or source == target
                              else {pair_key(source[0], target[0])})
                claims[pair_key(raw_name, raw_partner)] = candidates
        result[item["anchor"]] = {"structures": structures, "pairs": claims}
    return result


def evaluate() -> dict:
    cases = json.loads(MANIFEST.read_text())["cases"]
    assert all((ROOT / ARM / f"{case}.json").exists() for case in cases)
    generated_rows = 0
    for case in cases:
        reference_data = json.loads((ROOT / "reference" / f"{case}.json").read_text())
        generated_data = json.loads((ROOT / ARM / f"{case}.json").read_text())
        expected = [(row["anchor"], int(row["slice"])) for row in reference_data["slices"]]
        observed = [(row["anchor"], int(row["slice"])) for row in generated_data["slices"]]
        assert observed == expected, f"Reference-slice mismatch in {case}"
        generated_rows += len(observed)
    assert generated_rows == 244
    refs = {case: expand_levels(reference_levels_cached(case)) for case in cases}
    preds = {arm: {case: expand_levels(prediction_levels(case, arm)) for case in cases}
             for arm in COMPARE_ARMS}
    shared, per_case = evaluate_scope(refs, preds, cases, None, COMPARE_ARMS)
    shared["paired_reference_slice_minus"] = {}
    for other in ("volume", "e5", "template"):
        shared["paired_reference_slice_minus"][other] = paired_differences(
            per_case[ARM], per_case[other], cases)
        shared["paired_reference_slice_minus"][other]["all_claim_precision"] = \
            all_claim_paired(per_case[ARM], per_case[other], cases)

    # Validate the lightweight reference reconstruction against the mask-based
    # reconciled primary before using it for any new result.
    frozen = json.loads((ROOT / "anchor_reconciled_results.json").read_text())
    for arm in ("volume", "e5", "template"):
        for key in ("structure_recall", "relation_precision", "relation_recall", "relation_f1"):
            assert np.isclose(shared["arms"][arm]["micro"][key],
                              frozen["scopes"]["all_33"]["arms"][arm]["micro"][key])

    unique_preds = {arm: {case: expand_levels(prediction_levels_unique(case, arm))
                          for case in cases} for arm in ("volume", "e5", "template")}
    unique, _ = evaluate_scope(refs, unique_preds, cases, None, ("volume", "e5", "template"))
    result = {
        "experiment": "Post-freeze shared-reference-slice arm and unique-canonical-name sensitivity",
        "no_gpu": True,
        "generation_api_calls": "Only the shared-reference-slice arm; all other analyses use caches",
        "generation_model": "gpt-4o-mini-2024-07-18",
        "generation_date": "2026-12-05",
        "n_patients": 50,
        "n_physical_reference_rows": sum(len(json.loads((ROOT / 'reference' / f'{c}.json').read_text())['slices']) for c in cases),
        "n_expanded_proxy_positions": sum(len(refs[c]) for c in cases),
        "shared_reference_slice": shared,
        "unique_name_sensitivity": unique,
        "unique_name_definition": "Both raw names must resolve to exactly one canonical class; multi-candidate/coarse names are unresolved and count as all-claim failures.",
        "per_patient_counts_shared": per_case,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    summary = {"shared_reference_slice": {
        arm: {"micro": shared["arms"][arm]["micro"],
              "ci95": shared["arms"][arm]["micro_ci95"],
              "all_claim": shared["arms"][arm]["all_claim"]}
        for arm in COMPARE_ARMS},
        "paired": shared["paired_reference_slice_minus"],
        "unique_name": {arm: unique["arms"][arm]["micro"] for arm in ("volume", "e5", "template")},
        "output": str(OUT)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("generate", "evaluate", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cases = json.loads(MANIFEST.read_text())["cases"]
    if args.phase in ("generate", "all"):
        generate(cases[:args.limit] if args.limit else cases, args.workers)
    if args.phase in ("evaluate", "all"):
        evaluate()


if __name__ == "__main__":
    main()
