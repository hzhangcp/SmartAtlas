"""结构本体修正后的只读重评估；保留全部旧汇总，不调用 API。

修正包括：规范键精确解析、左右主支气管和升主动脉特异映射。固定参考
指标直接从原始叙述重建候选；2D/3D 补充指标对 E5/E6 原始输出重新核验，
不复用旧别名产生的 touching 缓存。保守分母分析同时升级为患者聚类。
"""
import json
from pathlib import Path

import numpy as np

from smartatlas.evaluate import CN_ALIAS, EN_ALIAS, resolve_name
from smartatlas.vocab import CANONICAL
from tools.run_e5_e2e_unconstrained import eval_e5_adjacency
from tools.unified_20case_compare import (
    CASE_DIR, DIR_E6, DIR_TS, DIR_VID, N_BOOT, SEED, collect_engine_arm,
    rg_masks, touching_2d,
)

NOTE = {
    "ontology_revision": "canonical keys resolve exactly; left/right main bronchi and ascending aorta map to specific canonical classes",
    "historical_results_preserved": True,
    "no_api_calls": True,
}

LEGACY_CN = dict(CN_ALIAS)
LEGACY_CN.update({"左主支气管": ["bronchi"], "右主支气管": ["bronchi"],
                  "升主动脉": ["aorta"]})
LEGACY_EN = dict(EN_ALIAS)
LEGACY_EN.update({"left main bronchus": ["bronchi"], "left mainstem bronchus": ["bronchi"],
                  "right main bronchus": ["bronchi"], "right mainstem bronchus": ["bronchi"],
                  "ascending aorta": ["aorta"]})


def legacy_resolve(name):
    text = str(name).strip()
    if text in LEGACY_CN:
        return LEGACY_CN[text]
    matches = [(a, k) for a, k in LEGACY_CN.items() if a in text]
    if matches:
        return sorted(matches, key=lambda x: -len(x[0]))[0][1]
    low = text.lower()
    if low in LEGACY_EN:
        return LEGACY_EN[low]
    matches = [(a, k) for a, k in LEGACY_EN.items() if a in low]
    if matches:
        return sorted(matches, key=lambda x: -len(x[0]))[0][1]
    return []


def raw_claims(structures):
    for row in structures:
        src = str(row.get("name", ""))
        for dst in row.get("adjacent_to", []) or []:
            yield src, str(dst)


def changed(src, dst):
    return legacy_resolve(src) != resolve_name(src) or legacy_resolve(dst) != resolve_name(dst)


def eval_one(src, dst, masks):
    return eval_e5_adjacency([{"name": src, "adjacent_to": [dst]}], masks)


def candidates_2d(src, dst, masks, z):
    pairs = [(a, b) for a in resolve_name(src) for b in resolve_name(dst) if a != b
             and masks.get(a) is not None and masks[a].any()
             and masks.get(b) is not None and masks[b].any()]
    values = [v for v in (touching_2d(masks, a, b, z) for a, b in pairs) if v is not None]
    return any(values) if values else None


def fresh_e5(cases):
    output = {}
    for case in cases:
        path = Path("data/mvp_batch/gemini-e2e-unconstrained") / f"{case}_B3.json"
        data = json.loads(path.read_text())
        masks = rg_masks(case)
        rows3d, rows2d = [], []
        unverifiable = 0
        reasons = {}
        for item in data["slices"]:
            z = int(item["slice"])
            ver_cache = {tuple(r["pair_raw"]): r for r in item.get("adjacency_eval", [])}
            unv_cache = {tuple(r["pair_raw"]): r for r in item.get("adjacency_unverifiable", [])}
            raw = item["llm"]["result"].get("structures", [])
            for src, dst in raw_claims(raw):
                key = (src, dst)
                evaluated = eval_one(src, dst, masks) if changed(src, dst) or (key not in ver_cache and key not in unv_cache) else None
                if evaluated is not None:
                    ver = evaluated["verifiable"][0] if evaluated["verifiable"] else None
                    unv = evaluated["unverifiable"][0] if evaluated["unverifiable"] else None
                else:
                    ver = ver_cache.get(key)
                    unv = unv_cache.get(key)
                if ver is not None:
                    rows3d.append(bool(ver["touching_3d"]))
                    rows2d.append(candidates_2d(src, dst, masks, z))
                else:
                    unverifiable += 1
                    reason = unv["reason"]
                    reasons[reason] = reasons.get(reason, 0) + 1
        output[case] = {"rows3d": rows3d, "rows2d": rows2d,
                        "n_claimed": len(rows3d) + unverifiable,
                        "n_unverifiable": unverifiable,
                        "unverifiable_by_reason": reasons}
    return output


def fresh_e6(cases):
    output = {}
    for case in cases:
        path = Path(DIR_E6) / f"{case}.json"
        data = json.loads(path.read_text())
        masks = rg_masks(case)
        evaluated_by_level = {x["level"]: x for x in data["levels"]}
        rows3d, rows2d = [], []
        unverifiable = 0
        reasons = {}
        for raw_level in data["llm"]["result"].get("levels", []):
            previous = evaluated_by_level.get(raw_level.get("level"), {})
            z_ref = previous.get("z_ref")
            ver_cache = {tuple(r["pair_raw"]): r for r in previous.get("adjacency_eval", [])}
            unv_cache = {tuple(r["pair_raw"]): r for r in previous.get("adjacency_unverifiable", [])}
            for src, dst in raw_claims(raw_level.get("structures", [])):
                key = (src, dst)
                evaluated = eval_one(src, dst, masks) if changed(src, dst) or (key not in ver_cache and key not in unv_cache) else None
                if evaluated is not None:
                    ver = evaluated["verifiable"][0] if evaluated["verifiable"] else None
                    unv = evaluated["unverifiable"][0] if evaluated["unverifiable"] else None
                else:
                    ver = ver_cache.get(key)
                    unv = unv_cache.get(key)
                if ver is not None:
                    rows3d.append(bool(ver["touching_3d"]))
                    rows2d.append(candidates_2d(src, dst, masks, int(z_ref)) if z_ref is not None else None)
                else:
                    unverifiable += 1
                    reason = unv["reason"]
                    reasons[reason] = reasons.get(reason, 0) + 1
        output[case] = {"rows3d": rows3d, "rows2d": rows2d,
                        "n_claimed": len(rows3d) + unverifiable,
                        "n_unverifiable": unverifiable,
                        "unverifiable_by_reason": reasons}
    return output


def conservative_patient(arms, pmap):
    from tools.a_unverifiable_sensitivity import estimate

    cases = sorted({c for values in pmap.values() for c in values})
    patients = sorted(pmap)

    def sampled(rng):
        return [c for p in rng.choice(patients, len(patients), replace=True) for c in pmap[p]]

    def summary(arm, dimension):
        point = estimate(arm, cases, dimension)
        rng = np.random.default_rng(SEED)
        boot = [estimate(arm, sampled(rng), dimension) for _ in range(N_BOOT)]
        return {"precision_all_claims_fail_if_unverifiable": round(point, 4),
                "patient_cluster_ci95": [round(float(np.percentile(boot, q)), 4)
                                           for q in (2.5, 97.5)]}

    def paired(a, b, dimension):
        point = estimate(a, cases, dimension) - estimate(b, cases, dimension)
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(N_BOOT):
            selected = sampled(rng)
            diffs.append(estimate(a, selected, dimension) - estimate(b, selected, dimension))
        return {"paired_diff_a_minus_b_pp": round(100 * point, 2),
                "diff_ci95_pp": [round(100 * float(np.percentile(diffs, q)), 2)
                                 for q in (2.5, 97.5)]}

    return {
        "experiment": "Ontology-corrected conservative sensitivity with patient-cluster bootstrap",
        **NOTE,
        "arms": {d: {name: summary(arm, d) for name, arm in arms.items()}
                 for d in ("2d", "3d")},
        "paired": {d: {"volume_minus_e5": paired(arms["volume"], arms["e5"], d),
                       "volume_minus_e6": paired(arms["volume"], arms["e6"], d)}
                   for d in ("2d", "3d")},
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED},
    }


def main():
    import tools.a_fixed_reference_coverage as fixed
    fixed.OUT = Path("results/a_fixed_reference_coverage_20case_patient_ontology.json")
    if not fixed.OUT.exists():
        fixed.main()
    data = json.loads(fixed.OUT.read_text())
    data.update(NOTE)
    fixed.OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    import tools.a_patient_cluster_stats as patient
    patient.collect_e5 = fresh_e5
    patient.collect_e6 = lambda cases: (fresh_e6(cases), [])
    patient.OUT = Path("results/a_patient_cluster_stats_ontology.json")
    patient.main()
    data = json.loads(patient.OUT.read_text())
    data.update(NOTE)
    patient.OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    cases = sorted(p.name for p in Path(CASE_DIR).glob("valid_*") if p.is_dir())
    arms = {"volume": collect_engine_arm(DIR_TS, cases),
            "video": collect_engine_arm(DIR_VID, cases),
            "e5": fresh_e5(cases), "e6": fresh_e6(cases)}
    pmap = patient.patient_map(cases)
    result = conservative_patient(arms, pmap)
    out = Path("results/a_unverifiable_sensitivity_20case_patient_ontology.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
