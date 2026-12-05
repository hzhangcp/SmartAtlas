#!/usr/bin/env python
"""C-FT-1：自由文本方向性空间声称审计（ACD 管不到的残余风险面量化）。

ACD 约束只覆盖 JSON 输出的 name/adjacent_to 字段；spatial_note / teaching_note /
slice_summary 为自由文本。本脚本用规则匹配抽取其中的方向性空间声称
（上方/下方/前方/后方/左侧/右侧/内侧/外侧 + 英文方向词），并用 RadGenome 银标准
3D 掩码的质心坐标核验"结构A 方向词 结构B"型声称的真伪。

声称抽取规则（保守，宁缺勿滥）：
  - 先做结构名匹配（vocab 同义词表，最长优先，匹配区间屏蔽后再找方向词，
    避免"左下叶"里的"左"被当成方向词）；
  - 方向词的宾语 = 方向词左侧 12 字符内最近的一个结构（中文语序 "B 上方"）；
  - 主语：spatial_note / teaching_note 取该字段所属结构；slice_summary 取宾语
    左侧 16 字符内最近的另一结构，找不到则记 unverifiable（单结构声称）；
  - 无主语/无宾语/主宾同结构的声称保留记录但标 unverifiable，不进错误率。

核验口径：全容积 3D 质心（不是单层 2D）；轴向约定经 sanity check 验证
（RadGenome valid_preprocessed 容积 affine 为单位阵，数组布局 (R,A,S)：
+x=患者右侧，+y=前侧，+z=头侧；体素即毫米）；方向差绝对值 <=5mm 判 ambiguous
（不计入错误率分母）。内侧/外侧以脊柱质心 x 为中线参照。

输入：results/c2_llm_c3_sft_8b_full.jsonl（无约束 SFT 臂，raw_text 在 rung1 下）
     results/acd_sft.jsonl（ACD 臂，raw_text 在顶层）
输出：results/freetext_risk_audit.jsonl（逐条声称）
     results/freetext_risk_audit_summary.json（臂×字段×方向词聚合 + Wilson CI
     + 每层词数/声称密度 + 轴向 sanity check）
运行：PYTHONPATH=. python tools/audit_freetext_direction.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, "tools")
from run_c2_llm_baselines import extract_json  # noqa: E402

from smartatlas.atlas_pipeline import load_case, radgenome_paths  # noqa: E402
from smartatlas.vocab import CANONICAL  # noqa: E402

RG_BASE = "data/RadGenome/dataset"
ARMS = {
    "sft": ("results/c2_llm_c3_sft_8b_full.jsonl",
            lambda r: r["rung1"]["raw_text"]),
    "acd": ("results/acd_sft.jsonl", lambda r: r["raw_text"]),
}
OUT_JSONL = Path("results/freetext_risk_audit.jsonl")
OUT_SUMMARY = Path("results/freetext_risk_audit_summary.json")

DEADZONE_MM = 5.0   # 与 mask_geometry.pair_relation 的 5mm 死区一致
OBJ_WINDOW = 12     # 方向词左侧找宾体的字符窗
SUBJ_WINDOW = 16    # slice_summary 中宾体左侧找主体的字符窗

# 方向词 -> 方向类别。中文为主（模型输出实测几乎全中文）；英文用词边界。
DIR_LEXICON = {
    "superior":  ["上方", "上面", "之上", "头侧", "颅侧", "偏上", "上侧",
                  "superior", "above", "cranial"],
    "inferior":  ["下方", "下面", "之下", "尾侧", "足侧", "偏下", "下侧",
                  "inferior", "below", "caudal"],
    "anterior":  ["前方", "前面", "腹侧", "前侧", "anterior", "ventral", "in front of"],
    "posterior": ["后方", "后面", "背侧", "后侧", "posterior", "dorsal", "behind"],
    "left":      ["左侧", "左边", "左方", "偏左", "left"],
    "right":     ["右侧", "右边", "右方", "偏右", "right"],
    "medial":    ["内侧", "medial"],
    "lateral":   ["外侧", "lateral"],
}

# vocab display_zh 之外的常用简称/别名（模型自由文本实际用词）
EXTRA_SYNONYMS = {
    "lung_upper_lobe_left":   ["左上叶", "左肺上叶", "左上肺叶"],
    "lung_lower_lobe_left":   ["左下叶", "左肺下叶", "左下肺叶"],
    "lung_upper_lobe_right":  ["右上叶", "右肺上叶", "右上肺叶"],
    "lung_middle_lobe_right": ["右中叶", "右肺中叶", "右中肺叶"],
    "lung_lower_lobe_right":  ["右下叶", "右肺下叶", "右下肺叶"],
    "trachea":                ["气管"],
    "bronchi":                ["支气管"],
    "heart":                  ["心脏"],
    "aorta":                  ["主动脉"],
    "ascending_aorta":        ["升主动脉"],
    "esophagus":              ["食管", "食道"],
    "spinal_cord":            ["脊髓"],
    "vertebrae":              ["脊柱", "椎体", "椎骨", "胸椎"],
    "sternum":                ["胸骨"],
    "pulmonary_artery":       ["肺动脉"],
    "pulmonary_vein":         ["肺静脉"],
    "superior_vena_cava":     ["上腔静脉"],
    "inferior_vena_cava":     ["下腔静脉"],
    "brachiocephalic_trunk":  ["头臂干"],
    "common_carotid_left":    ["左颈总动脉"],
    "common_carotid_right":   ["右颈总动脉"],
    "subclavian_artery_left":  ["左锁骨下动脉"],
    "subclavian_artery_right": ["右锁骨下动脉"],
    "brachiocephalic_vein_left":  ["左头臂静脉"],
    "brachiocephalic_vein_right": ["右头臂静脉"],
    "atrium_left":            ["左心房"],
    "atrium_right":           ["右心房"],
    "ventricle_left":         ["左心室"],
    "ventricle_right":        ["右心室"],
    "thyroid":                ["甲状腺"],
    "thymus":                 ["胸腺"],
    "main_bronchus_left":     ["左主支气管"],
    "main_bronchus_right":    ["右主支气管"],
}


# OOD（腹盆 TS / 头颈 SAT）结构的中文别名：模型 OOD 零样本输出实测用词
# （见于 results/acd_sft_ap.jsonl / acd_sft_hn.jsonl 的 spatial_note）。
# 仅供 ACD-v2 方向约束的宾语识别（build_synonym_table(include_ood=True)）；
# 默认不并入，胸部 C-FT-1 审计口径不受影响。
EXTRA_SYNONYMS_OOD = {
    # 腹盆（TS 命名）。单字 胃/肝/脾/胰 经 _SAFE_SINGLE_CHAR_SYN 白名单收录
    # （smartatlas/acd.py；肾/肠 因左右/结直肠歧义不收单字）
    "liver":                ["肝脏", "肝", "肝右叶"],
    "spleen":               ["脾脏", "脾"],
    "kidney_left":          ["左肾", "左侧肾脏"],
    "kidney_right":         ["右肾", "右侧肾脏"],
    "stomach":              ["胃", "胃脏"],
    "pancreas":             ["胰腺", "胰", "胰脏"],
    "colon":                ["结肠"],
    "iliopsoas_left":       ["左髂腰肌", "左侧髂腰肌"],
    "iliopsoas_right":      ["右髂腰肌", "右侧髂腰肌"],
    "vertebrae_L1":         ["第一腰椎", "腰1椎体", "L1椎体", "腰椎"],
    # 头颈（SAT 命名；颈总动脉/食管/甲状腺/气管与胸部别名一致，已在
    # CANONICAL/EXTRA_SYNONYMS 中）
    "brainstem":            ["脑干"],
    "larynx":               ["喉", "喉部", "喉腔"],
    "mandible":             ["下颌骨", "下颌"],
    "parotid_left":         ["左腮腺", "左侧腮腺"],
    "parotid_right":        ["右腮腺", "右侧腮腺"],
    "vertebrae_C1":         ["寰椎", "第一颈椎", "颈1椎体", "C1椎体", "颈椎"],
}


def build_synonym_table(include_ood: bool = False):
    """canonical -> 同义词列表（去重）。include_ood=True 时并入 OOD 别名。"""
    table = defaultdict(list)
    extra = dict(EXTRA_SYNONYMS)
    if include_ood:
        for k, v in EXTRA_SYNONYMS_OOD.items():
            extra.setdefault(k, []).extend(v)
    # OOD 结构（不在胸部 CANONICAL 中）以自身为 canonical 键
    canon_keys = set(CANONICAL) | (set(EXTRA_SYNONYMS_OOD) if include_ood
                                   else set())
    for canonical in canon_keys:
        info = CANONICAL.get(canonical, {})
        syns = [info.get("zh"), canonical, canonical.replace("_", " ")]
        for k in ("ts", "rg"):
            if info.get(k) and info[k] != "__derive__":
                syns.append(info[k])
        syns += extra.get(canonical, [])
        for s in syns:
            if s and s not in table[canonical]:
                table[canonical].append(s)
    return table


def compile_structure_regex(table):
    """最长优先交替匹配；ASCII 同义词加词边界，忽略大小写。"""
    alts = []
    for canonical, syns in table.items():
        for s in syns:
            esc = re.escape(s)
            if s.isascii():
                esc = rf"\b{esc}\b"
            alts.append((len(s), canonical, esc))
    alts.sort(key=lambda t: -t[0])
    pat = re.compile("|".join(f"({a[2]})" for a in alts), re.IGNORECASE)
    owners = [a[1] for a in alts]
    return pat, owners


def compile_dir_regex():
    alts = []
    for cat, words in DIR_LEXICON.items():
        for w in words:
            esc = re.escape(w)
            if w.isascii():
                esc = rf"\b{esc}\b"
            alts.append((len(w), cat, w, esc))
    alts.sort(key=lambda t: -t[0])
    pat = re.compile("|".join(f"({a[3]})" for a in alts), re.IGNORECASE)
    cats = [a[1] for a in alts]
    words = [a[2] for a in alts]
    return pat, cats, words


def find_structures(text, pat, owners):
    """返回 [(start, end, canonical)]，finditer 左到右不重叠。"""
    spans = []
    for m in pat.finditer(text):
        gidx = next(i for i, g in enumerate(m.groups()) if g is not None)
        spans.append((m.start(), m.end(), owners[gidx]))
    return spans


def clause_of(text, start, end):
    """取包含 [start,end) 的分句（按 。，；！？\n 切），供人工抽查。"""
    seps = "。，；！？!?\n"
    lo = max(text.rfind(s, 0, start) for s in seps) + 1
    his = [text.find(s, end) for s in seps if text.find(s, end) != -1]
    hi = min(his) + 1 if his else len(text)
    return text[lo:hi].strip()


def extract_claims(text, field, subject, case, slice_idx, struct_pat, owners,
                   dir_pat, dir_cats, dir_words):
    """从单个自由文本字段抽取方向声称。

    宾语定位（2026-10-27 修复语序覆盖）：
    - 先在方向词**左侧** OBJ_WINDOW 字符内找最近结构（"位于胃的右侧"语序）；
    - 左侧无候选则在方向词**右侧** OBJ_WINDOW 字符内找最近结构
      （"右侧与胃接触"/"前方可见脊柱"语序）；
    - 两侧窗口都严禁跨子句（边界 。，；！？!?\\n）——旧版左窗会跨子句抓到
      上一句的宾语，制造假 (subject, object, dir) 三元组（AP 约束臂残余
      错误的主因，见登记表 C-ACD-9c）。
    """
    spans = find_structures(text, struct_pat, owners)
    claims = []
    seps = "。，；！？!?\n"
    for m in dir_pat.finditer(text):
        gidx = next(i for i, g in enumerate(m.groups()) if g is not None)
        d_start, d_end = m.start(), m.end()
        # 跳过落在结构名区间内的方向词（如英文 "left lung upper lobe" 的 left）
        if any(s <= d_start < e for s, e, _ in spans):
            continue
        # 子句边界（宾语窗口不得越界）
        lo = max(text.rfind(s, 0, d_start) for s in seps) + 1
        his = [text.find(s, d_end) for s in seps
               if text.find(s, d_end) != -1]
        hi = min(his) if his else len(text)
        # 宾体：先左侧窗口（就近），无候选再右侧窗口（就近），排除主语自身
        cands = [(e, c) for s, e, c in spans
                 if s >= lo and d_start - OBJ_WINDOW <= e <= d_start
                 and c != subject]
        if cands:
            obj = max(cands)[1]
            obj_start = min(s for s, e, c in spans
                            if c == obj and d_start - OBJ_WINDOW <= e <= d_start
                            and s >= lo)
        else:
            rcands = [(s, c) for s, e, c in spans
                      if d_end <= s <= d_end + OBJ_WINDOW and e <= hi
                      and c != subject]
            obj = min(rcands)[1] if rcands else None
            obj_start = min(rcands)[0] if rcands else None
        subj = subject
        if field == "slice_summary" and obj is not None:
            # 主体：宾体 span 起点左侧 SUBJ_WINDOW 字符内最近的另一结构
            scands = [(e, c) for s, e, c in spans
                      if c != obj and e <= obj_start
                      and obj_start - e <= SUBJ_WINDOW]
            subj = max(scands)[1] if scands else None
        claims.append({
            "case": case, "slice": slice_idx, "field": field,
            "field_subject": subject,
            "clause": clause_of(text, d_start, d_end),
            "dir_word": dir_words[gidx], "dir_cat": dir_cats[gidx],
            "subject": subj, "object": obj,
        })
    return claims


class _LazyCentroids(dict):
    """按结构名懒加载质心的映射（OOD：TS/SAT 目录按单文件存放，全量加载
    太慢）；文件缺失/空掩码视同 mask_missing（KeyError / not in）。
    质心 = 体素质心经该 mask 自身 affine 转世界系——与
    tools/build_direction_facts_ood.py 同一加载路径、同一轴向约定。"""

    def __init__(self, mask_dir: Path):
        super().__init__()
        self._dir = mask_dir
        self._missing = set()

    def _load(self, name):
        if name in self._missing:
            raise KeyError(name)
        p = self._dir / f"{name}.nii.gz"
        ok = p.exists()
        if ok:
            im = nib.load(str(p))
            m = im.get_fdata() > 0.5
            ok = m.any()
        if not ok:
            self._missing.add(name)
            raise KeyError(name)
        cv = np.argwhere(m).mean(axis=0)
        v = (im.affine @ np.append(cv, 1.0))[:3]
        dict.__setitem__(self, name, v)
        return v

    def __contains__(self, name):
        if dict.__contains__(self, name):
            return True
        try:
            self._load(name)
            return True
        except KeyError:
            return False

    def __getitem__(self, name):
        if dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        return self._load(name)


# OOD mask 目录模板（与 build_direction_facts_ood.py 同一来源）
TS_MASK_DIR = "data/TotalSegmentator/{case}/segmentations"
SAT_HN_MASK_DIR = "experiments/hn_eval/sat_nano_backmapped/{case}"


class CaseGeometry:
    """按病例缓存掩码质心（世界坐标 mm；RadGenome affine 单位阵 => 体素≈mm）。

    dataset="rg"（默认，C-FT-1 胸部口径不变）；dataset="ts"（腹盆
    TotalSegmentator）/ "sat_hn"（头颈 SAT backmapped）走 OOD 懒加载。
    """

    def __init__(self, dataset: str = "rg"):
        assert dataset in ("rg", "ts", "sat_hn")
        self.cache = {}
        self.dataset = dataset

    def centroids(self, case):
        if case not in self.cache:
            if self.dataset == "rg":
                vol, mdir = radgenome_paths(RG_BASE, case)
                _, masks, affine = load_case(vol, mdir, "rg",
                                             load_volume=False)
                cen = {}
                for n, m in masks.items():
                    cv = np.argwhere(m).mean(axis=0)
                    cen[n] = (affine @ np.append(cv, 1.0))[:3]
                self.cache[case] = cen
            else:
                template = (TS_MASK_DIR if self.dataset == "ts"
                            else SAT_HN_MASK_DIR)
                self.cache[case] = _LazyCentroids(
                    Path(template.format(case=case)))
        return self.cache[case]


def verify_claim(claim, geo):
    """返回 (verdict, margin_mm)。verdict ∈ true/false/ambiguous/mask_missing。"""
    a, b, cat = claim["subject"], claim["object"], claim["dir_cat"]
    if not a or not b:
        return "unverifiable", None
    cen = geo.centroids(claim["case"])
    if a not in cen or b not in cen:
        return "mask_missing", None
    diff = cen[a] - cen[b]  # (R, A, S) 布局：+x 右, +y 前, +z 头
    axis_checks = {
        "superior":  diff[2], "inferior": -diff[2],
        "anterior":  diff[1], "posterior": -diff[1],
        "left":     -diff[0], "right":     diff[0],
    }
    if cat in axis_checks:
        d = float(axis_checks[cat])
    else:  # medial / lateral：以脊柱（或脊髓）质心 x 为中线
        mid_src = "vertebrae" if "vertebrae" in cen else (
            "spinal_cord" if "spinal_cord" in cen else None)
        if mid_src is None:
            return "mask_missing", None
        mid = cen[mid_src][0]
        da, db = abs(cen[a][0] - mid), abs(cen[b][0] - mid)
        d = float(db - da) if cat == "medial" else float(da - db)
    if d > DEADZONE_MM:
        return "true", round(d, 1)
    if d < -DEADZONE_MM:
        return "false", round(d, 1)
    return "ambiguous", round(d, 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(ctr - half), 4), round(float(ctr + half), 4)]


def field_word_count(text):
    """中文按字符计、英文按词计（论文用规模量，非同语种精确词数）。"""
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    en = len(re.findall(r"[A-Za-z_]+", text))
    return cjk + en


def sanity_check(cases, geo):
    """轴向约定先验核验：气管在心脏上方、心脏/胸骨在脊柱前方、左肺在右肺左侧。"""
    res = {"trachea_above_heart": [0, 0], "heart_anterior_to_vertebrae": [0, 0],
           "sternum_anterior_to_vertebrae": [0, 0],
           "left_lung_left_of_right_lung": [0, 0]}
    for case in cases:
        cen = geo.centroids(case)
        def bump(key, ok):
            res[key][0] += int(ok)
            res[key][1] += 1
        if "trachea" in cen and "heart" in cen:
            bump("trachea_above_heart", cen["trachea"][2] > cen["heart"][2])
        if "heart" in cen and "vertebrae" in cen:
            bump("heart_anterior_to_vertebrae",
                 cen["heart"][1] > cen["vertebrae"][1])
        if "sternum" in cen and "vertebrae" in cen:
            bump("sternum_anterior_to_vertebrae",
                 cen["sternum"][1] > cen["vertebrae"][1])
        if "lung_lower_lobe_left" in cen and "lung_lower_lobe_right" in cen:
            bump("left_lung_left_of_right_lung",
                 cen["lung_lower_lobe_left"][0] < cen["lung_lower_lobe_right"][0])
    return {k: {"pass": v[0], "n": v[1]} for k, v in res.items()}


def aggregate(claims):
    """按 字段×方向类别 与总计聚合。"""
    def blank():
        return {"claims": 0, "verifiable": 0, "errors": 0, "ambiguous": 0,
                "unverifiable": 0, "mask_missing": 0}
    by_fd = defaultdict(blank)
    total = blank()
    for c in claims:
        for cell in (by_fd[(c["field"], c["dir_cat"])], total):
            cell["claims"] += 1
            v = c["verdict"]
            if v in ("true", "false"):
                cell["verifiable"] += 1
                cell["errors"] += int(v == "false")
            elif v == "ambiguous":
                cell["ambiguous"] += 1
            elif v == "mask_missing":
                cell["mask_missing"] += 1
            else:
                cell["unverifiable"] += 1
    def finalize(cell):
        cell = dict(cell)
        n, k = cell["verifiable"], cell["errors"]
        cell["error_rate"] = round(k / n, 4) if n else None
        cell["error_wilson95"] = wilson(k, n)
        return cell
    return {
        "total": finalize(total),
        "by_field_dir": {f"{f}|{d}": finalize(c) for (f, d), c in
                         sorted(by_fd.items())},
    }


def main(dataset: str = "rg", include_ood: bool = False):
    # dataset: rg（胸部，C-FT-1 默认口径）/ ts（腹盆）/ sat_hn（头颈）
    table = build_synonym_table(include_ood=include_ood)
    struct_pat, owners = compile_structure_regex(table)
    dir_pat, dir_cats, dir_words = compile_dir_regex()
    geo = CaseGeometry(dataset=dataset)

    all_claims = {}
    arm_meta = {}
    for arm, (path, get_raw) in ARMS.items():
        claims, parse_fail, n_slices = [], 0, 0
        words = defaultdict(list)   # field -> 每层总词数列表
        claims_per_slice, verif_per_slice = [], []
        for line in open(path):
            r = json.loads(line)
            d = extract_json(get_raw(r))
            if d is None:
                parse_fail += 1
                continue
            n_slices += 1
            case, z = r["case"], r["slice"]
            n_verif_slice = 0
            field_texts = [("slice_summary", d.get("slice_summary") or "", None)]
            for s in d.get("structures", []):
                if not isinstance(s, dict):
                    continue
                name = s.get("name") if isinstance(s.get("name"), str) else None
                field_texts.append(("spatial_note",
                                    s.get("spatial_note") or "", name))
                field_texts.append(("teaching_note",
                                    s.get("teaching_note") or "", name))
            n_claim_slice = 0
            for field, text, subj in field_texts:
                words[field].append(field_word_count(text))
                for c in extract_claims(text, field, subj, case, z,
                                        struct_pat, owners,
                                        dir_pat, dir_cats, dir_words):
                    c["arm"] = arm
                    verdict, margin = verify_claim(c, geo)
                    c["verdict"], c["margin_mm"] = verdict, margin
                    n_verif_slice += int(verdict in ("true", "false"))
                    n_claim_slice += 1
                    claims.append(c)
            claims_per_slice.append(n_claim_slice)
            verif_per_slice.append(n_verif_slice)
        all_claims[arm] = claims
        arm_meta[arm] = {
            "parse_fail": parse_fail, "n_slices": n_slices,
            "mean_words_per_slice_by_field": {
                f: round(float(np.mean(v)), 1) for f, v in sorted(words.items())},
            "claims_per_slice_mean": round(float(np.mean(claims_per_slice)), 3),
            "claims_per_slice_median": float(np.median(claims_per_slice)),
            "verifiable_claims_per_slice_mean":
                round(float(np.mean(verif_per_slice)), 3),
        }
        print(f"[{arm}] slices={n_slices} parse_fail={parse_fail} "
              f"claims={len(claims)}", flush=True)

    test_cases = sorted({c["case"] for arm in all_claims.values()
                         for c in arm})
    sanity = sanity_check(test_cases, geo)
    print("sanity:", json.dumps(sanity))

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for arm in ARMS:
            for c in all_claims[arm]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "experiment": "C-FT-1 自由文本方向声称残余风险审计",
        "date": "2026-10-25",
        "dataset": dataset, "include_ood_synonyms": include_ood,
        "inputs": {a: p for a, (p, _) in ARMS.items()},
        "convention": ("RadGenome valid_preprocessed 容积 affine=单位阵，"
                       "数组布局 (R,A,S)：+x=患者右、+y=前、+z=头侧；"
                       "体素≈mm；死区 ±5mm => ambiguous 不计错误率；"
                       "内/外侧以脊柱（缺则脊髓）质心 x 为中线"),
        "sanity_check": sanity,
        "arms": {a: {**arm_meta[a], **aggregate(all_claims[a])}
                 for a in ARMS},
    }
    with OUT_SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({a: summary["arms"][a]["total"] for a in ARMS},
                     ensure_ascii=False, indent=1))
    print(f"saved {OUT_JSONL} / {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
