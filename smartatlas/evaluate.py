"""自动化评估：B1 像素漂移、B1/B3 命名正确性、B3 毗邻关系几何核验。

指标定义（与实验设计框架 §3.2 对齐）：
  - 点落掩码率：预测点是否落入对应结构掩码（该层）
  - 漂移距离：预测点到掩码最近边缘的体素数（距离变换）
  - 命名三级评分：exact（规范结构一致）/ parent（父级一致）/ wrong
  - 毗邻精确率：B3 声称的毗邻对是否通过 3D 几何接触检验

命名匹配走别名表（GPT 输出为中文自由文本 -> 规范键，支持一对多，
如"右肺"命中右侧任一肺叶即算 exact）。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from smartatlas.vocab import CANONICAL

# 中文别名 -> 规范键候选列表（按优先级）
CN_ALIAS = {
    "气管": ["trachea"], "主支气管": ["bronchi"], "支气管": ["bronchi"],
    "左主支气管": ["main_bronchus_left"], "右主支气管": ["main_bronchus_right"],
    "心脏": ["heart"], "心": ["heart"],
    "主动脉": ["aorta"], "主动脉弓": ["aorta"], "升主动脉": ["ascending_aorta"],
    "降主动脉": ["aorta"], "胸主动脉": ["aorta"],
    "肺动脉": ["pulmonary_artery"], "肺动脉干": ["pulmonary_artery"],
    "主肺动脉": ["pulmonary_artery"], "肺静脉": ["pulmonary_vein"],
    "上腔静脉": ["superior_vena_cava"], "食管": ["esophagus"], "食道": ["esophagus"],
    "脊髓": ["spinal_cord"], "胸骨": ["sternum"],
    "脊柱": ["vertebrae"], "椎体": ["vertebrae"], "胸椎": ["vertebrae"],
    "左肺上叶": ["lung_upper_lobe_left"], "左上叶": ["lung_upper_lobe_left"],
    "左肺下叶": ["lung_lower_lobe_left"], "左下叶": ["lung_lower_lobe_left"],
    "右肺上叶": ["lung_upper_lobe_right"], "右上叶": ["lung_upper_lobe_right"],
    "右肺中叶": ["lung_middle_lobe_right"], "右中叶": ["lung_middle_lobe_right"],
    "右肺下叶": ["lung_lower_lobe_right"], "右下叶": ["lung_lower_lobe_right"],
    "左肺": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
    "右肺": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
    "肺": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
           "lung_middle_lobe_right", "lung_lower_lobe_right"],
    # E5 无约束臂扩充：CANONICAL 扩展集结构的常用中文称呼
    # （只增不改，不影响既有臂的缓存口径）
    "甲状腺": ["thyroid"], "胸腺": ["thymus"],
    "颈椎": ["vertebrae"], "腰椎": ["vertebrae"],
    "左锁骨下动脉": ["subclavian_artery_left"],
    "右锁骨下动脉": ["subclavian_artery_right"],
    "锁骨下动脉": ["subclavian_artery_left", "subclavian_artery_right"],
    "左颈总动脉": ["common_carotid_left"], "右颈总动脉": ["common_carotid_right"],
    "颈总动脉": ["common_carotid_left", "common_carotid_right"],
    "头臂干": ["brachiocephalic_trunk"], "头臂动脉": ["brachiocephalic_trunk"],
    "左头臂静脉": ["brachiocephalic_vein_left"],
    "右头臂静脉": ["brachiocephalic_vein_right"],
    "头臂静脉": ["brachiocephalic_vein_left", "brachiocephalic_vein_right"],
    "下腔静脉": ["inferior_vena_cava"],
    "左心房": ["atrium_left"], "右心房": ["atrium_right"],
    "左心室": ["ventricle_left"], "右心室": ["ventricle_right"],
}

# 英文别名 -> 规范键候选（Gemini 等模型用英文作答；键必须全小写，
# resolve_name 对输入做 lower() 后匹配，规则与中文别名一致：取最长匹配）
EN_ALIAS = {
    "trachea": ["trachea"], "main bronchus": ["bronchi"], "mainstem bronchus": ["bronchi"],
    "left main bronchus": ["main_bronchus_left"],
    "left mainstem bronchus": ["main_bronchus_left"],
    "right main bronchus": ["main_bronchus_right"],
    "right mainstem bronchus": ["main_bronchus_right"],
    "bronchus": ["bronchi"], "bronchi": ["bronchi"],
    "heart": ["heart"], "cardiac": ["heart"],
    "ascending aorta": ["ascending_aorta"], "descending aorta": ["aorta"],
    "aortic arch": ["aorta"], "thoracic aorta": ["aorta"], "aorta": ["aorta"],
    "pulmonary artery": ["pulmonary_artery"], "pulmonary trunk": ["pulmonary_artery"],
    "main pulmonary artery": ["pulmonary_artery"],
    "pulmonary vein": ["pulmonary_vein"],
    "superior vena cava": ["superior_vena_cava"], "svc": ["superior_vena_cava"],
    "esophagus": ["esophagus"], "oesophagus": ["esophagus"],
    "spinal cord": ["spinal_cord"], "sternum": ["sternum"],
    "vertebral body": ["vertebrae"], "vertebra": ["vertebrae"],
    "thoracic spine": ["vertebrae"],
    "left upper lobe": ["lung_upper_lobe_left"],
    "left lower lobe": ["lung_lower_lobe_left"],
    "right upper lobe": ["lung_upper_lobe_right"],
    "right middle lobe": ["lung_middle_lobe_right"],
    "right lower lobe": ["lung_lower_lobe_right"],
    "left lung": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
    "right lung": ["lung_upper_lobe_right", "lung_middle_lobe_right",
                   "lung_lower_lobe_right"],
    "lung": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
             "lung_middle_lobe_right", "lung_lower_lobe_right"],
    # E5 无约束臂扩充：CANONICAL 扩展集结构的常用英文称呼（只增不改）
    "thyroid": ["thyroid"], "thyroid gland": ["thyroid"],
    "thymus": ["thymus"],
    "left subclavian artery": ["subclavian_artery_left"],
    "right subclavian artery": ["subclavian_artery_right"],
    "subclavian artery": ["subclavian_artery_left", "subclavian_artery_right"],
    "left common carotid artery": ["common_carotid_left"],
    "right common carotid artery": ["common_carotid_right"],
    "common carotid artery": ["common_carotid_left", "common_carotid_right"],
    "carotid artery": ["common_carotid_left", "common_carotid_right"],
    "brachiocephalic trunk": ["brachiocephalic_trunk"],
    "brachiocephalic artery": ["brachiocephalic_trunk"],
    "left brachiocephalic vein": ["brachiocephalic_vein_left"],
    "right brachiocephalic vein": ["brachiocephalic_vein_right"],
    "brachiocephalic vein": ["brachiocephalic_vein_left",
                             "brachiocephalic_vein_right"],
    "inferior vena cava": ["inferior_vena_cava"], "ivc": ["inferior_vena_cava"],
    "left atrium": ["atrium_left"], "right atrium": ["atrium_right"],
    "left ventricle": ["ventricle_left"], "right ventricle": ["ventricle_right"],
    "cervical vertebrae": ["vertebrae"], "spine": ["vertebrae"],
}

# 父级映射（命名部分正确判定），与 vocab.CANONICAL 的 parent 对齐
PARENTS = {
    "lung_upper_lobe_left": ["lung_left", "lung"],
    "lung_lower_lobe_left": ["lung_left", "lung"],
    "lung_upper_lobe_right": ["lung_right", "lung"],
    "lung_middle_lobe_right": ["lung_right", "lung"],
    "lung_lower_lobe_right": ["lung_right", "lung"],
    "trachea": ["airway"], "bronchi": ["airway"],
    "main_bronchus_left": ["airway"], "main_bronchus_right": ["airway"],
    "aorta": ["great_vessel"], "ascending_aorta": ["great_vessel"],
    "pulmonary_artery": ["great_vessel"],
    "pulmonary_vein": ["great_vessel"], "superior_vena_cava": ["great_vessel"],
}

# 父级组 -> 成员（parent 判定时展开）
PARENT_GROUPS = {
    "lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
    "lung_right": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
    "lung": list(PARENTS.keys())[:5],
    "airway": ["trachea", "bronchi", "main_bronchus_left", "main_bronchus_right"],
    "great_vessel": ["aorta", "ascending_aorta", "pulmonary_artery",
                     "pulmonary_vein", "superior_vena_cava"],
}


def resolve_name(cn_name: str) -> list[str]:
    """规范键直接保留；自由文本按中英文最长别名匹配为规范键候选。"""
    cn_name = cn_name.strip()
    # 系统与模板输出本身使用规范键。必须先精确识别，否则下划线名称会
    # 被子串别名（如 lung、bronchus）错误展开为多个候选。
    if cn_name in CANONICAL:
        return [cn_name]
    low = cn_name.lower()
    if low in CANONICAL:
        return [low]
    if cn_name in CN_ALIAS:
        return CN_ALIAS[cn_name]
    matches = [(alias, keys) for alias, keys in CN_ALIAS.items() if alias in cn_name]
    if matches:
        matches.sort(key=lambda m: -len(m[0]))
        return matches[0][1]
    if low in EN_ALIAS:
        return EN_ALIAS[low]
    matches = [(alias, keys) for alias, keys in EN_ALIAS.items() if alias in low]
    if matches:
        matches.sort(key=lambda m: -len(m[0]))
        return matches[0][1]
    return []


def point_in_any_mask(x: int, y: int, mask_slices: dict[str, np.ndarray],
                      candidates: list[str]) -> tuple[bool, float, str | None]:
    """点 (x,y) 是否落入任一候选结构掩码；返回 (命中, 最小漂移体素数, 命中结构名)。"""
    best = (False, float("inf"), None)
    for name in candidates:
        m = mask_slices.get(name)
        if m is None or not m.any():
            continue
        if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x]:
            return (True, 0.0, name)
        dt = ndimage.distance_transform_edt(~m)
        d = float(dt[y, x]) if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] else float("inf")
        if d < best[1]:
            best = (False, d, name)
    return best


def eval_b1_slice(llm_structures: list[dict],
                  mask_slices: dict[str, np.ndarray]) -> list[dict]:
    """B1 单层评估：每个预测结构 -> 命名匹配 + 点落掩码 + 漂移距离。

    同时按 y 翻转约定（原点在左下）复算一次——多模态模型的坐标约定
    不稳定，两种约定的差异本身是需要量化的现象。
    """
    height = next(iter(mask_slices.values())).shape[0]
    rows = []
    for s in llm_structures:
        name = s["name"]
        x, y = int(round(s["point"][0])), int(round(s["point"][1]))
        candidates = resolve_name(name)
        if not candidates:
            rows.append({"name": name, "matched": False, "reason": "name_unresolved"})
            continue
        hit, drift, hit_name = point_in_any_mask(x, y, mask_slices, candidates)
        hit_f, drift_f, _ = point_in_any_mask(x, height - 1 - y, mask_slices, candidates)
        rows.append({"name": name, "matched": True, "candidates": candidates,
                     "point": [x, y], "point_in_mask": hit,
                     "drift_voxels": None if hit else round(drift, 1),
                     "nearest_structure": hit_name,
                     "point_in_mask_yflip": hit_f,
                     "drift_voxels_yflip": None if hit_f else round(drift_f, 1)})
    return rows


def touching_3d(ma: np.ndarray, mb: np.ndarray,
                dilation_radius: int = 1) -> bool:
    """3D 接触判定：ma 膨胀 dilation_radius 体素后与 mb 是否有交集。

    dilation_radius=0 时为无膨胀的直接相交判定（scipy binary_dilation 的
    iterations=0 语义是"膨胀至收敛"，故 0 需单独处理）。判定是方向性的：
    只膨胀 ma；白名单内 (a, b) 与 (b, a) 是两条独立声称。
    """
    if dilation_radius < 0:
        raise ValueError("dilation_radius must be >= 0")
    if dilation_radius == 0:
        return bool((ma & mb).any())
    return bool((ndimage.binary_dilation(ma, iterations=dilation_radius) & mb).any())


def eval_b3_adjacency(llm_structures: list[dict],
                      masks_3d: dict[str, np.ndarray],
                      dilation_radius: int = 1) -> list[dict]:
    """B3 毗邻声称的几何核验：声称对在两结构 3D 掩码上是否有接触。

    dilation_radius 默认 1 体素（既有口径，行为不变）。"""
    rows = []
    known = set(masks_3d.keys())
    for s in llm_structures:
        src = s["name"]
        if src not in known:
            continue
        for dst in s.get("adjacent_to", []):
            if dst not in known or dst == src:
                continue
            ma, mb = masks_3d[src], masks_3d[dst]
            touching = touching_3d(ma, mb, dilation_radius)
            rows.append({"pair": [src, dst], "touching_3d": touching})
    return rows


def summarize_b1(per_case_rows: list[list[dict]]) -> dict:
    """汇总 B1 指标：点落掩码率、漂移距离分布（含 y 翻转约定对照）。"""
    matched = [r for rows in per_case_rows for r in rows if r.get("matched")]
    if not matched:
        return {"n": 0}

    def _stats(hit_key, drift_key):
        hits = sum(1 for r in matched if r[hit_key])
        # 点在图像外时漂移为 inf：按约 369x369 实际评测网格对角线（522 体素）封顶
        cap = 522.0
        drifts = [min(r[drift_key], cap) for r in matched if not r[hit_key]
                  and r[drift_key] is not None]
        return {
            "point_in_mask_rate": round(hits / len(matched), 4),
            "pixel_drift_rate": round(1 - hits / len(matched), 4),
            "drift_median_voxels": float(np.median(drifts)) if drifts else None,
            "drift_p90_voxels": float(np.percentile(drifts, 90)) if drifts else None,
        }

    unresolved = sum(1 for rows in per_case_rows for r in rows if not r.get("matched"))
    return {
        "n_annotations": len(matched),
        "n_unresolved_names": unresolved,
        "origin_top_left": _stats("point_in_mask", "drift_voxels"),
        "origin_bottom_left": _stats("point_in_mask_yflip", "drift_voxels_yflip"),
    }
