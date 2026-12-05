"""A 修订：固定参考结构/关系集合下的覆盖率、精确率与 F1。

参考目标由同一 20 例的 v3 银标准层（病例+anchor）固定：结构为该层非空的
31 个教学规范结构，关系为 geometry_touching_pairs。每个原始无序声称对只计
一次；别名产生多个候选时，任一候选匹配即覆盖，但不在分母中重复展开。
结果为参考集一致性，不是人工金标准。实际TS模板与LLM同输入；银标准模板仅作
构造性上界诊断。输出同时包含患者聚类micro区间和患者等权macro分布。
"""
import json
from pathlib import Path

import numpy as np

from smartatlas.evaluate import resolve_name
from smartatlas.vocab import CANONICAL
from tools.unified_20case_compare import (
    CASE_DIR, DIR_E5, DIR_E6, DIR_TS, DIR_VID, N_BOOT, SEED, rg_masks,
)

REF = Path("data/mvp_batch/gpt-4o-mini-v3")
TEMPLATE_TS = Path("data/mvp_batch/template-tsmask")
OUT = Path("results/a_fixed_reference_coverage_20case_patient.json")


def pkey(a, b):
    return tuple(sorted((a, b)))


def resolved_pair(raw_a, raw_b):
    return {pkey(a, b) for a in resolve_name(str(raw_a))
            for b in resolve_name(str(raw_b)) if a != b}


def add_claim(claims, raw_a, raw_b):
    claims[pkey(str(raw_a), str(raw_b))] = resolved_pair(raw_a, raw_b)


def resolved_names(raw):
    return set(resolve_name(str(raw)))


def reference():
    result = {}
    for case_path in sorted(Path(CASE_DIR).glob("valid_*")):
        case = case_path.name
        data = json.loads((REF / f"{case}_B3.json").read_text())
        masks = rg_masks(case)
        levels = {}
        for item in data["slices"]:
            z = int(item["slice"])
            structures = {n for n in CANONICAL if masks.get(n) is not None
                          and masks[n][:, :, z].any()}
            pairs = {pkey(*p) for p in item["geometry_touching_pairs"]}
            levels[item["anchor"]] = {"structures": structures, "pairs": pairs}
        result[case] = levels
    return result


def collect_engine(directory, cases):
    output = {}
    for case in cases:
        data = json.loads((Path(directory) / f"{case}_B3.json").read_text())
        levels = {}
        for item in data["slices"]:
            claims = {}
            for row in item.get("adjacency_eval_silver", []):
                add_claim(claims, *row["pair"])
            structures = set()
            for st in item["llm"]["result"].get("structures", []):
                structures.update(resolved_names(st.get("name", "")))
            levels[item["anchor"]] = {"structures": structures, "pairs": claims}
        output[case] = levels
    return output


def collect_e5(cases):
    output = {}
    for case in cases:
        data = json.loads((Path(DIR_E5) / f"{case}_B3.json").read_text())
        levels = {}
        for item in data["slices"]:
            claims = {}
            for row in item.get("adjacency_eval", []):
                add_claim(claims, *row["pair_raw"])
            structures = set()
            for st in item["llm"]["result"].get("structures", []):
                structures.update(resolved_names(st.get("name", "")))
            levels[item["anchor"]] = {"structures": structures, "pairs": claims}
        output[case] = levels
    return output


def collect_e6(cases):
    output = {}
    for case in cases:
        data = json.loads((Path(DIR_E6) / f"{case}.json").read_text())
        levels = {}
        for item in data["levels"]:
            claims = {}
            for row in item.get("adjacency_eval", []):
                add_claim(claims, *row["pair_raw"])
            structures = set()
            source = next((x for x in data["llm"]["result"]["levels"]
                           if x["level"] == item["level"]), None)
            for st in (source or {}).get("structures", []):
                structures.update(resolved_names(st.get("name", "")))
            levels[item["anchor"]] = {"structures": structures, "pairs": claims}
        output[case] = levels
    return output


def counts(ref_levels, pred_levels):
    target_s_n = sum(len(v["structures"]) for v in ref_levels.values())
    target_p_n = sum(len(v["pairs"]) for v in ref_levels.values())
    pred_s_n = sum(len(v["structures"]) for v in pred_levels.values())
    pred_p_n = sum(len(v["pairs"]) for v in pred_levels.values())
    covered_s = 0
    true_positive_claims = 0
    covered_target_pairs = 0
    for anchor, ref in ref_levels.items():
        pred = pred_levels.get(anchor, {"structures": set(), "pairs": {}})
        covered_s += len(ref["structures"] & pred["structures"])
        matched_targets = set()
        for candidates in pred["pairs"].values():
            matched = candidates & ref["pairs"]
            if matched:
                true_positive_claims += 1
                matched_targets.update(matched)
        covered_target_pairs += len(matched_targets)
    return {"target_structures": target_s_n, "predicted_structures": pred_s_n,
            "covered_structures": covered_s, "target_pairs": target_p_n,
            "predicted_pairs": pred_p_n,
            "true_positive_claims": true_positive_claims,
            "covered_target_pairs": covered_target_pairs}


def metrics(per_case, selected=None):
    selected = list(selected) if selected is not None else sorted(per_case)
    total = {k: sum(per_case[c][k] for c in selected) for k in
             next(iter(per_case.values()))}
    p = (total["true_positive_claims"] / total["predicted_pairs"]
         if total["predicted_pairs"] else None)
    r = (total["covered_target_pairs"] / total["target_pairs"]
         if total["target_pairs"] else None)
    f = 2 * p * r / (p + r) if p is not None and r is not None and p + r else None
    return {"structure_recall": total["covered_structures"] / total["target_structures"],
            "relation_precision": p, "relation_recall": r, "relation_f1": f, **total}


def patient_macro(per_case):
    """每患者等权宏平均；同一患者的多个 volume 先合并，避免 volume 权重。"""
    from tools.a_patient_cluster_stats import patient_map
    pmap = patient_map(sorted(per_case))
    rows = []
    for p, cases in sorted(pmap.items()):
        m = metrics(per_case, cases)
        precision = m["relation_precision"] or 0.0
        recall = m["relation_recall"] or 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"patient": p, "structure_recall": m["structure_recall"],
                     "relation_precision": precision, "relation_recall": recall,
                     "relation_f1": f1})
    keys = ("structure_recall", "relation_precision", "relation_recall", "relation_f1")
    return {**{k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys},
            "relation_f1_quantiles": [round(float(np.percentile(
                [r["relation_f1"] for r in rows], q)), 4) for q in (25, 50, 75)],
            "zero_division": 0, "per_patient": rows}


def with_ci(per_case):
    from tools.a_patient_cluster_stats import patient_map
    pmap = patient_map(sorted(per_case))
    patients = sorted(pmap)
    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in ("structure_recall", "relation_precision", "relation_recall", "relation_f1")}
    for _ in range(N_BOOT):
        sampled_patients = rng.choice(patients, len(patients), replace=True)
        sampled = [c for p in sampled_patients for c in pmap[p]]
        values = metrics(per_case, sampled)
        for key in boot:
            if values[key] is not None:
                boot[key].append(values[key])
    point = metrics(per_case)
    for key in boot:
        point[key] = round(point[key], 4) if point[key] is not None else None
        point[key + "_patient_cluster_ci95"] = [round(float(np.percentile(boot[key], q)), 4)
                                                  for q in (2.5, 97.5)]
    point["patient_macro"] = patient_macro(per_case)
    point["bootstrap"] = {"unit": "patient", "n_boot": N_BOOT, "seed": SEED,
                          "n_volumes": len(per_case), "n_patients": len(pmap)}
    return point


def paired_metrics(a, b):
    from tools.a_patient_cluster_stats import patient_map
    pmap = patient_map(sorted(a))
    patients = sorted(pmap)
    rng = np.random.default_rng(SEED)
    keys = ("relation_precision", "relation_recall", "relation_f1")
    boot = {k: [] for k in keys}
    for _ in range(N_BOOT):
        sampled_patients = rng.choice(patients, len(patients), replace=True)
        sampled = [c for p in sampled_patients for c in pmap[p]]
        va, vb = metrics(a, sampled), metrics(b, sampled)
        for key in keys:
            boot[key].append(va[key] - vb[key])
    output = {}
    for key in keys:
        diff = metrics(a)[key] - metrics(b)[key]
        output[key + "_diff_a_minus_b_pp"] = round(100 * diff, 2)
        output[key + "_diff_ci95_pp"] = [round(100 * float(np.percentile(boot[key], q)), 2)
                                           for q in (2.5, 97.5)]
    output["n_volumes"] = len(a)
    output["n_patients"] = len(pmap)
    return output


def main():
    cases = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    refs = reference()
    template = {c: {a: {"structures": level["structures"],
                         "pairs": {p: {p} for p in level["pairs"]}}
                    for a, level in levels.items()} for c, levels in refs.items()}
    arms = {
        "volume": collect_engine(DIR_TS, cases),
        "video": collect_engine(DIR_VID, cases),
        "e5": collect_e5(cases),
        "e6": collect_e6(cases),
        "template_silver_upper_bound": template,
        "template_ts": collect_engine(TEMPLATE_TS, cases),
    }
    per_case_counts = {name: {c: counts(refs[c], arm[c]) for c in cases}
                       for name, arm in arms.items()}
    result = {
        "experiment": "A fixed-reference structure/relation coverage on the unified 20 cases",
        "date": "2026-11-18", "no_api_calls": True,
        "reference": "v3 silver-standard reference slice per case and anchor; "
                     "31 teaching structures and its geometry_touching_pairs",
        "claim_rule": "one raw unordered claim = one denominator unit; aliases never multiply claims; "
                      "any resolved candidate matching the reference counts as covered",
        "caveat": "Reference-set consistency, not human-verified anatomy; unresolved names excluded "
                  "from pair precision and reported in the unified-caliber table.",
        "arms": {name: with_ci(counts_by_arm) for name, counts_by_arm in per_case_counts.items()},
        "paired_volume": {other: paired_metrics(per_case_counts["volume"], per_case_counts[other])
                          for other in ("e5", "e6", "template_ts")},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for name, values in result["arms"].items():
        print(name, json.dumps(values, ensure_ascii=False))
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
