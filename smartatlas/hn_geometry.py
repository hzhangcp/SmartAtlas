"""头颈几何原语（E2 零样本迁移试点用，仿 ap_geometry）。

锚点为**暂定定义**（未经医生签字；仅用于模型行为对照实验，不用于教学产出）。
后端 = SAT-Nano（TS 无头颈 OAR 类）；评估 = in-fact 口径（无需人类银标准）。
"""
from __future__ import annotations

import numpy as np

from smartatlas.ap_geometry import _max_area_slice, _world_z

# 头颈教学结构（K2 探测可用的大结构；小结构如视神经/垂体不承诺）
HN_ANCHORS = {
    "brainstem_max": {"zh": "脑干最大截面层（暂定）"},
    "parotid_max": {"zh": "腮腺最大截面层（暂定）"},
    "mandible_max": {"zh": "下颌骨最大截面层（暂定）"},
    "larynx_max": {"zh": "喉最大截面层（暂定）"},
    "thyroid_max": {"zh": "甲状腺最大截面层（暂定）"},
}

# 毗邻白名单（头颈 10 结构内解剖上可判定的对）
HN_ADJACENCY_PAIRS = [
    ("brainstem", "vertebrae_C1"), ("brainstem", "esophagus"),
    ("parotid_left", "mandible"), ("parotid_right", "mandible"),
    ("parotid_left", "common_carotid_left"),
    ("parotid_right", "common_carotid_right"),
    ("larynx", "esophagus"), ("larynx", "thyroid"),
    ("thyroid", "trachea"), ("thyroid", "esophagus"),
    ("thyroid", "common_carotid_left"), ("thyroid", "common_carotid_right"),
    ("trachea", "esophagus"),
    ("mandible", "vertebrae_C1"),
]

HN_STRUCTURES = sorted({s for p in HN_ADJACENCY_PAIRS for s in p})


def select_hn_slices(masks: dict[str, np.ndarray],
                     affine: np.ndarray) -> list[dict]:
    """头颈暂定锚点层面选择（最大截面类，跨 FOV 稳定）。头->尾排序。"""
    anchor_of = {
        "brainstem_max": "brainstem",
        "parotid_max": "parotid_left",
        "mandible_max": "mandible",
        "larynx_max": "larynx",
        "thyroid_max": "thyroid",
    }
    out = {}
    for anchor, struct in anchor_of.items():
        z = _max_area_slice(masks.get(struct, np.zeros(1)))
        if z is not None:
            out[anchor] = z
    n = next(iter(masks.values())).shape[2]
    world_z = _world_z(affine, n)
    selected = [{"slice": z, "anchor": a, "anchor_zh": HN_ANCHORS[a]["zh"]}
                for a, z in out.items()]
    selected.sort(key=lambda c: -world_z[c["slice"]])
    return selected
