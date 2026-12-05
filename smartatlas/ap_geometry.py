"""腹盆几何原语（K6 骨架 / K2 稳定性分析用）。

锚点为**暂定定义**（C1 §4.1 草案的工程化，未经医生签字）：
正式词表以《新部位教学层面定义表（医生把关版）》为准后修订。
为双后端公平比较，仅使用已映射的 12 个结构（TS/SAT 同名）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# 腹部暂定锚点（kind 说明见 select_abdominal_slices）
ABDOMEN_ANCHORS = {
    "liver_dome": {"zh": "肝最大截面层（暂定：第一肝门代理）"},
    "pancreas_body": {"zh": "胰体最大截面层（暂定：腹腔干/SMA 代理）"},
    "renal_hilum": {"zh": "肾门层（双肾共存最大层）"},
    "aortic_bifurcation": {"zh": "腹主动脉分叉层"},
}

# 毗邻白名单（12 结构内解剖上可判定的对；用于后端间 F1 比较）
AP_ADJACENCY_PAIRS = [
    ("liver", "stomach"), ("liver", "inferior_vena_cava"),
    ("liver", "aorta"), ("liver", "colon"),
    ("spleen", "kidney_left"), ("spleen", "stomach"), ("spleen", "pancreas"),
    ("pancreas", "stomach"), ("pancreas", "aorta"),
    ("pancreas", "inferior_vena_cava"), ("pancreas", "colon"),
    ("kidney_left", "aorta"), ("kidney_right", "inferior_vena_cava"),
    ("kidney_left", "iliopsoas_left"), ("kidney_right", "iliopsoas_right"),
    ("aorta", "inferior_vena_cava"), ("aorta", "vertebrae_L1"),
    ("stomach", "colon"),
]

AP_STRUCTURES = sorted({s for p in AP_ADJACENCY_PAIRS for s in p})


def _world_z(affine: np.ndarray, n: int) -> np.ndarray:
    return affine[2, 3] + np.arange(n) * affine[2, 2]


def _max_area_slice(mask: np.ndarray) -> int | None:
    if not mask.any():
        return None
    return int(np.argmax(mask.sum(axis=(0, 1))))


def _bifurcation_slice(mask: np.ndarray, affine: np.ndarray,
                       min_component: int = 20) -> int | None:
    """1 个连通域分裂为 >=2 个的层（头->尾检测；复用 carina_slice 逻辑的原语版）。"""
    if not mask.any():
        return None
    n = mask.shape[2]
    world_z = _world_z(affine, n)
    order = np.argsort(-world_z)  # 头侧 -> 尾侧
    n_comp = np.zeros(n, dtype=int)
    for z in range(n):
        if mask[:, :, z].any():
            _, n_comp[z] = ndimage.label(mask[:, :, z])
    for i in range(1, n):
        if n_comp[order[i - 1]] == 1 and n_comp[order[i]] >= 2:
            z = order[i]
            lab, k = ndimage.label(mask[:, :, z])
            sizes = [int((lab == j).sum()) for j in range(1, k + 1)]
            if sum(s >= min_component for s in sizes) >= 2:
                return int(z)
    return None


def _renal_hilum_slice(kidney_l: np.ndarray, kidney_r: np.ndarray) -> int | None:
    """双肾共存层中较小一侧面积最大的层（肾门代理）。"""
    if not kidney_l.any() or not kidney_r.any():
        return None
    al = kidney_l.sum(axis=(0, 1)).astype(float)
    ar = kidney_r.sum(axis=(0, 1)).astype(float)
    both = np.minimum(al, ar)
    return int(np.argmax(both)) if both.max() > 0 else None


def select_abdominal_slices(masks: dict[str, np.ndarray],
                            affine: np.ndarray) -> list[dict]:
    """腹部暂定锚点层面选择。返回 [{slice, anchor, anchor_zh}]，头->尾排序。"""
    out = {}
    z = _max_area_slice(masks.get("liver", np.zeros(1)))
    if z is not None:
        out["liver_dome"] = z
    z = _max_area_slice(masks.get("pancreas", np.zeros(1)))
    if z is not None:
        out["pancreas_body"] = z
    if "kidney_left" in masks and "kidney_right" in masks:
        z = _renal_hilum_slice(masks["kidney_left"], masks["kidney_right"])
        if z is not None:
            out["renal_hilum"] = z
    if "aorta" in masks:
        z = _bifurcation_slice(masks["aorta"], affine)
        if z is not None:
            out["aortic_bifurcation"] = z

    n = next(iter(masks.values())).shape[2]
    world_z = _world_z(affine, n)
    selected = [{"slice": z, "anchor": a,
                 "anchor_zh": ABDOMEN_ANCHORS[a]["zh"]}
                for a, z in out.items()]
    selected.sort(key=lambda c: -world_z[c["slice"]])
    return selected
