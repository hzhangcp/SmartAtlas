"""SmartAtlas 掩码几何推导工具链.

从多结构分割掩码（TotalSegmentator 数据格式：每例一个 segmentations/ 目录，
内含每个结构一个 nii.gz）推导"二阶银标准"：
  - 锚点层面（结构最大截面层、质心层、头/尾端层、隆突层）
  - 结构对接触（毗邻）关系
  - 结构对相对方位（前/后、左/右、上/下，基于患者坐标系质心差）
  - 结构对距离（质心距、最小表面距）

输出为结构化 JSON，供自动化评估框架第一层（银标准自动核验）使用。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import nibabel as nib
import numpy as np
from scipy import ndimage


# TotalSegmentator v2 中胸部教学相关的结构子集
THORACIC_STRUCTURES = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
    "trachea", "heart", "aorta", "esophagus",
    "pulmonary_vein", "superior_vena_cava", "inferior_vena_cava",
    "brachiocephalic_trunk", "brachiocephalic_vein_left", "brachiocephalic_vein_right",
    "subclavian_artery_left", "subclavian_artery_right",
    "common_carotid_artery_left", "common_carotid_artery_right",
    "sternum", "thyroid_gland", "spinal_cord",
]

# 教学上关心的毗邻关系候选对（白名单，避免 O(n^2) 全对组合）
ADJACENCY_PAIRS = [
    ("trachea", "esophagus"),
    ("trachea", "aorta"),
    ("trachea", "superior_vena_cava"),
    ("heart", "lung_middle_lobe_right"),
    ("heart", "lung_lower_lobe_left"),
    ("heart", "lung_lower_lobe_right"),
    ("heart", "esophagus"),
    ("aorta", "esophagus"),
    ("aorta", "lung_upper_lobe_left"),
    ("superior_vena_cava", "lung_upper_lobe_right"),
    ("pulmonary_vein", "heart"),
    ("lung_upper_lobe_right", "lung_middle_lobe_right"),
    ("lung_middle_lobe_right", "lung_lower_lobe_right"),
    ("lung_upper_lobe_left", "lung_lower_lobe_left"),
    ("lung_upper_lobe_right", "lung_lower_lobe_right"),
    ("esophagus", "lung_lower_lobe_left"),
    ("esophagus", "lung_lower_lobe_right"),
]


@dataclass
class StructureGeometry:
    name: str
    voxel_count: int
    volume_ml: float
    centroid_mm: list[float]          # 患者坐标系 (L/R, A/P, S/I 依 affine 而定)
    centroid_slice: int               # 质心所在轴位层索引
    max_area_slice: int               # 最大截面所在层索引
    first_slice: int                  # 头侧端层（最小 z 索引依数组方向）
    last_slice: int                   # 尾侧端层
    z_extent_mm: float


@dataclass
class PairRelation:
    structure_a: str
    structure_b: str
    touching: bool                    # 是否有表面接触（经 dilation_radius 体素膨胀判定，默认 1）
    contact_voxels: int
    min_surface_distance_mm: float
    centroid_distance_mm: float
    relative_position: list[str] = field(default_factory=list)  # a 相对 b，如 ["anterior", "right"]


def load_masks(seg_dir: str, structures: list[str]) -> dict[str, np.ndarray]:
    """加载 segmentations/ 目录下存在的结构掩码，返回 {name: bool array}。"""
    masks = {}
    for name in structures:
        path = os.path.join(seg_dir, f"{name}.nii.gz")
        if os.path.exists(path):
            masks[name] = nib.load(path).get_fdata() > 0.5
    return masks


def _reference_affine(seg_dir: str, masks: dict[str, np.ndarray]) -> np.ndarray:
    """从任一掩码文件取 affine（同例所有掩码共享网格）。"""
    for name in masks:
        return nib.load(os.path.join(seg_dir, f"{name}.nii.gz")).affine
    raise ValueError(f"no masks found in {seg_dir}")


def structure_geometry(name: str, mask: np.ndarray, affine: np.ndarray) -> StructureGeometry | None:
    """单结构的几何量：层面锚点 + 质心（患者坐标）。"""
    if not mask.any():
        return None
    spacing = np.abs(np.diag(affine)[:3])
    voxel_vol_ml = float(np.prod(spacing)) / 1000.0

    slice_areas = mask.sum(axis=(0, 1))  # 每轴位层体素数
    z_indices = np.nonzero(slice_areas)[0]
    max_area_slice = int(np.argmax(slice_areas))

    coords_vox = np.argwhere(mask)
    centroid_vox = coords_vox.mean(axis=0)
    centroid_mm = (affine @ np.append(centroid_vox, 1.0))[:3].tolist()

    return StructureGeometry(
        name=name,
        voxel_count=int(mask.sum()),
        volume_ml=round(float(mask.sum()) * voxel_vol_ml, 2),
        centroid_mm=[round(v, 1) for v in centroid_mm],
        centroid_slice=int(round(centroid_vox[2])),
        max_area_slice=max_area_slice,
        first_slice=int(z_indices[0]),
        last_slice=int(z_indices[-1]),
        z_extent_mm=round(float(z_indices[-1] - z_indices[0] + 1) * spacing[2], 1),
    )


def carina_slice(trachea: np.ndarray, affine: np.ndarray | None = None) -> dict:
    """隆突层估计：气管掩码由 1 个连通域分裂为 2 个的层（无分裂则取最尾端层）。

    返回 {"carina_slice": int|None, "method": "bifurcation"|"inferior_end"}。
    若提供 affine（轴对齐假设），按患者坐标将层面从头侧向尾侧排序后检测
    1 -> >=2 的分裂跳变，解剖方向明确；无分裂时取世界坐标最尾端层。
    未提供 affine 时退化为数组顺序，两个方向的 1<->>=2 跳变均接受。
    """
    if not trachea.any():
        return {"carina_slice": None, "method": None}
    n_slices = trachea.shape[2]
    n_components = np.zeros(n_slices, dtype=int)
    for z in range(n_slices):
        sl = trachea[:, :, z]
        if sl.any():
            _, n_components[z] = ndimage.label(sl)

    # 层面排序：头侧 -> 尾侧
    if affine is not None:
        world_z = affine[2, 3] + np.arange(n_slices) * affine[2, 2]
        order = np.argsort(-world_z)  # 世界 z 大 = 头侧
    else:
        order = np.arange(n_slices)
    n_ord = n_components[order]

    # 沿 头->尾 方向找 1 -> >=2 的跳变（气管 -> 左右主支气管）
    split_candidates = [order[i] for i in range(1, n_slices)
                        if n_ord[i - 1] == 1 and n_ord[i] >= 2]
    if affine is None:
        split_candidates += [order[i] for i in range(1, n_slices)
                             if n_ord[i - 1] >= 2 and n_ord[i] == 1]
    if split_candidates:
        # 排除噪声小分支：要求分裂后至少两个组分各 >= 20 体素
        for z in split_candidates:
            lab, n = ndimage.label(trachea[:, :, z])
            sizes = [int((lab == k).sum()) for k in range(1, n + 1)]
            if sum(s >= 20 for s in sizes) >= 2:
                return {"carina_slice": int(z), "method": "bifurcation"}
        return {"carina_slice": int(split_candidates[0]), "method": "bifurcation"}
    z_indices = np.nonzero(trachea.sum(axis=(0, 1)))[0]
    if affine is not None:
        world_z_present = affine[2, 3] + z_indices * affine[2, 2]
        inferior = z_indices[int(np.argmin(world_z_present))]
        return {"carina_slice": int(inferior), "method": "inferior_end"}
    return {"carina_slice": int(z_indices[-1]), "method": "inferior_end"}


def pair_relation(name_a: str, mask_a: np.ndarray,
                  name_b: str, mask_b: np.ndarray,
                  affine: np.ndarray,
                  dilation_radius: int = 1) -> PairRelation | None:
    """结构对毗邻/方位/距离关系。

    dilation_radius 默认 1 体素（既有口径，行为不变）；0 表示无膨胀直接相交。"""
    if not mask_a.any() or not mask_b.any():
        return None
    spacing = np.abs(np.diag(affine)[:3])

    # 接触判定：a 膨胀 dilation_radius 体素后与 b 的交集
    if dilation_radius < 0:
        raise ValueError("dilation_radius must be >= 0")
    dilated_a = (mask_a if dilation_radius == 0
                 else ndimage.binary_dilation(mask_a, iterations=dilation_radius))
    contact = dilated_a & mask_b
    touching = bool(contact.any())

    # 最小表面距：对 b 做距离变换（体素单位），取 a 边界上的最小值
    dt = ndimage.distance_transform_edt(~mask_b, sampling=spacing)
    boundary_a = mask_a & ~ndimage.binary_erosion(mask_a)
    if not boundary_a.any():
        boundary_a = mask_a
    min_dist = float(dt[boundary_a].min())

    ca = np.argwhere(mask_a).mean(axis=0)
    cb = np.argwhere(mask_b).mean(axis=0)
    ca_mm = (affine @ np.append(ca, 1.0))[:3]
    cb_mm = (affine @ np.append(cb, 1.0))[:3]
    centroid_dist = float(np.linalg.norm(ca_mm - cb_mm))

    # 相对方位：基于患者坐标轴差值（假定 affine 近似轴对齐，取每轴主方向）
    diff = ca_mm - cb_mm
    axis_labels = _axis_labels(affine)
    relations = []
    for axis in range(3):
        if abs(diff[axis]) > 5.0:  # 5 mm 死区，避免噪声方位
            pos_word, neg_word = axis_labels[axis]
            relations.append(pos_word if diff[axis] > 0 else neg_word)
    return PairRelation(
        structure_a=name_a, structure_b=name_b,
        touching=touching, contact_voxels=int(contact.sum()),
        min_surface_distance_mm=round(min_dist, 2),
        centroid_distance_mm=round(centroid_dist, 1),
        relative_position=relations,
    )


def _axis_labels(affine: np.ndarray) -> list[tuple[str, str]]:
    """根据 affine 每列主方向推断患者坐标轴标签（返回 (正方向词, 负方向词)）。

    基于 nibabel 的 aff2axcodes，轴对齐假设下成立；斜切扫描需另行处理。
    """
    from nibabel.orientations import aff2axcodes
    codes = aff2axcodes(affine)  # 如 ('L','P','S') 表示数组轴正方向朝 Left/Posterior/Superior
    words = {
        "L": ("left", "right"), "R": ("right", "left"),
        "A": ("anterior", "posterior"), "P": ("posterior", "anterior"),
        "S": ("superior", "inferior"), "I": ("inferior", "superior"),
    }
    return [words[c] for c in codes]


def process_case(seg_dir: str,
                 structures: list[str] | None = None,
                 pairs: list[tuple[str, str]] | None = None) -> dict:
    """处理单例：输出锚点层面 + 毗邻关系 + 隆突层的结构化 JSON。"""
    structures = structures or THORACIC_STRUCTURES
    pairs = pairs if pairs is not None else ADJACENCY_PAIRS

    masks = load_masks(seg_dir, structures)
    affine = _reference_affine(seg_dir, masks)

    geometries = {}
    for name, mask in masks.items():
        g = structure_geometry(name, mask, affine)
        if g:
            geometries[name] = asdict(g)

    relations = []
    for a, b in pairs:
        if a in masks and b in masks:
            r = pair_relation(a, masks[a], b, masks[b], affine)
            if r:
                relations.append(asdict(r))

    result = {
        "case": os.path.basename(os.path.dirname(seg_dir.rstrip("/"))),
        "structures_found": sorted(masks.keys()),
        "anchor_slices": geometries,
        "carina": carina_slice(masks["trachea"], affine) if "trachea" in masks else None,
        "adjacency": relations,
    }
    return result


if __name__ == "__main__":
    import sys
    seg_dir = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    result = process_case(seg_dir)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"saved {out_path}")
    else:
        print(text)
