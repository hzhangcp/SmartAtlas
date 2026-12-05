"""SmartAtlas 主 pipeline：CT 容积 + 分割掩码 -> 关键层面 -> 渲染 -> GPT 讲解 -> 图谱 JSON。

支持两种运行臂：
  - B3（解耦系统）: 掩码定位 + GPT 命名讲解（narrate_atlas）
  - B1（纯 MLLM 基线）: 无掩码先验，GPT 自行识别+像素定位（identify_structures）

数据源适配：
  - RadGenome: volume = valid_preprocessed/<p>/<s>/<vol>.nii.gz,
               masks  = valid_anatomy_mask/seg_<vol>/<rg_name>.nii.gz
  - TotalSegmentator: volume = <case>/ct.nii.gz,
               masks  = <case>/segmentations/<ts_name>.nii.gz
"""

from __future__ import annotations

import json
import os

import nibabel as nib
import numpy as np

from smartatlas.llm import AtlasLLM
from smartatlas.mask_geometry import carina_slice, structure_geometry
from smartatlas.slice_render import render_slice, structure_positions
from smartatlas.vocab import ANCHOR_DEFINITIONS, CANONICAL, mask_name


def _derive_main_bronchi(masks: dict[str, np.ndarray], affine: np.ndarray) -> None:
    """从 bronchie 掩码派生左/右主支气管：取隆突足侧的 bronchie 体素，
    以隆突层气管质心的患者 x 为界分左右两簇（主支气管在此向两侧分开，
    连通域常连为一体，故不按连通域而按 x 符号划分）。in-place 写入 masks。"""
    if "bronchie" not in masks or "trachea" not in masks:
        return
    from nibabel.orientations import aff2axcodes

    tr = masks["trachea"]
    res = carina_slice(tr, affine)
    if res["carina_slice"] is None:
        return
    z_carina = res["carina_slice"]
    world_z = affine[2, 3] + np.arange(masks["bronchie"].shape[2]) * affine[2, 2]

    below = masks["bronchie"].copy()
    below[:, :, world_z >= world_z[z_carina]] = False
    if below.sum() < 40:
        return
    # 隆突层气管质心的患者 x
    tr_sl = tr[:, :, z_carina]
    if not tr_sl.any():
        return
    xs_vox = np.nonzero(tr_sl)[0].mean()
    x_ref = affine[0, 3] + xs_vox * affine[0, 0]

    coords = np.argwhere(below)
    wx = affine[0, 3] + coords[:, 0] * affine[0, 0]
    axcodes = aff2axcodes(affine)
    # is_left[i]：体素 i 是否在中线患者左侧
    if axcodes[0] == "R":   # 世界 x 增大 = 朝右
        is_left = wx < x_ref
    else:                    # 世界 x 增大 = 朝左
        is_left = wx > x_ref
    left = np.zeros_like(below)
    right = np.zeros_like(below)
    cl, cr = coords[is_left], coords[~is_left]
    if len(cl) >= 30:
        left[tuple(cl.T)] = True
        masks["main_bronchus_left"] = left
    if len(cr) >= 30:
        right[tuple(cr.T)] = True
        masks["main_bronchus_right"] = right


def load_case(volume_path: str, mask_dir: str, dataset: str,
              load_volume: bool = True) -> tuple[np.ndarray | None, dict, np.ndarray]:
    """加载容积与各规范结构的 3D 掩码。返回 (ct 数组, {canonical: mask}, affine)。

    load_volume=False 时只读 header 取 affine、不加载体数据（纯几何分析用，
    省一半以上 I/O），返回的 ct 为 None。"""
    img = nib.load(volume_path)
    ct = img.get_fdata() if load_volume else None
    affine = img.affine
    masks = {}
    for canonical in CANONICAL:
        if canonical == "vertebrae":
            # 单节椎体合并：rg 为 "* vertebrae N (tn)"，ts 为 "vertebrae_T*" 等
            union = None
            for f in os.listdir(mask_dir):
                if "vertebrae" in f.lower() and f.endswith(".nii.gz"):
                    m = nib.load(os.path.join(mask_dir, f)).get_fdata() > 0.5
                    union = m if union is None else (union | m)
            if union is not None and union.any():
                masks["vertebrae"] = union
            continue
        name = mask_name(canonical, dataset)
        if not name or name == "__derive__":
            continue
        path = os.path.join(mask_dir, f"{name}.nii.gz")
        if os.path.exists(path):
            m = nib.load(path).get_fdata() > 0.5
            if m.any():
                masks[canonical] = m
    _derive_main_bronchi(masks, affine)
    return ct, masks, affine


def _slice_world_z(affine: np.ndarray, n_slices: int) -> np.ndarray:
    return affine[2, 3] + np.arange(n_slices) * affine[2, 2]


def select_key_slices(masks: dict[str, np.ndarray], affine: np.ndarray,
                      min_gap: int = 2) -> list[dict]:
    """T1 关键层面选择：胸部教学经典五层面，全部由掩码几何定义。

    返回 [{"slice": int, "anchor": str, "anchor_zh": str}, ...]，按头->尾排序。
    """
    n_slices = next(iter(masks.values())).shape[2]
    world_z = _slice_world_z(affine, n_slices)

    def areas(name):
        m = masks.get(name)
        return m.sum(axis=(0, 1)) if m is not None else np.zeros(n_slices, dtype=int)

    def superior_most(name):
        a = areas(name)
        idx = np.nonzero(a)[0]
        return int(idx[np.argmax(world_z[idx])]) if len(idx) else None

    candidates = []
    carina_res = carina_slice(masks["trachea"], affine) if "trachea" in masks else None
    z_carina = carina_res["carina_slice"] if carina_res else None

    for anchor, spec in ANCHOR_DEFINITIONS.items():
        z = None
        if spec["kind"] == "carina":
            z = z_carina
        elif spec["kind"] == "max_area":
            st = spec["structure"]
            if st in masks:
                g = structure_geometry(st, masks[st], affine)
                z = g.max_area_slice if g else None
        elif spec["kind"] == "thoracic_inlet":
            # 头臂静脉与气管同时存在的最头侧区域；回退：气管最头侧层
            z_tr = superior_most("trachea")
            for v in ("brachiocephalic_vein_left", "brachiocephalic_vein_right"):
                z_v = superior_most(v)
                if z_tr is not None and z_v is not None:
                    mid = (world_z[z_tr] + world_z[z_v]) / 2
                    z = int(np.argmin(np.abs(world_z - mid)))
                    break
            if z is None:
                z = z_tr
        elif spec["kind"] == "aortic_arch":
            # SVC 形成处即主动脉弓水平（其最头侧层）；回退：隆突头侧主动脉最大截面
            z = superior_most("superior_vena_cava")
            if z is None and "aorta" in masks and z_carina is not None:
                a = areas("aorta").astype(float)
                a[~(world_z > world_z[z_carina])] = 0
                z = int(np.argmax(a)) if a.max() > 0 else None
        elif spec["kind"] == "ap_window":
            # 主动脉弓与隆突之间的中层（主肺动脉窗）；需弓层已知且间距 >2 层
            z_arch = superior_most("superior_vena_cava")
            if z_arch is not None and z_carina is not None:
                if abs(z_arch - z_carina) > 2:
                    mid = (z_arch + z_carina) / 2
                    z = int(round(mid))
        if z is not None:
            candidates.append({"slice": int(z), "anchor": anchor,
                               "anchor_zh": spec["zh"]})

    candidates.sort(key=lambda c: -world_z[c["slice"]])  # 头 -> 尾
    selected = []
    for c in candidates:
        if selected and abs(c["slice"] - selected[-1]["slice"]) < min_gap:
            selected[-1]["anchor"] += "+" + c["anchor"]
            selected[-1]["anchor_zh"] += "＋" + c["anchor_zh"]
        else:
            selected.append(c)
    return selected


def run_case(volume_path: str, mask_dir: str, dataset: str,
             arm: str = "B3", llm: AtlasLLM | None = None,
             window: str = "lung", out_dir: str | None = None) -> dict:
    """单例端到端。arm: 'B3' | 'B1'。"""
    ct, masks, affine = load_case(volume_path, mask_dir, dataset)
    slices = select_key_slices(masks, affine)
    llm = llm or AtlasLLM()

    case_id = os.path.basename(volume_path).replace(".nii.gz", "")
    result = {"case": case_id, "dataset": dataset, "arm": arm,
              "window": window, "slices": []}

    for s in slices:
        z = s["slice"]
        ct_slice = ct[:, :, z]
        mask_slices = {name: m[:, :, z] for name, m in masks.items()}
        positions = structure_positions(mask_slices)
        present = {n: p for n, p in positions.items() if p.get("present")}

        if arm == "B3":
            rgb = render_slice(ct_slice, mask_slices, window, draw_contours=True)
            located = [{"name": n, "centroid_px": p["centroid_px"]}
                       for n, p in present.items()]
            llm_out = llm.narrate_atlas(rgb, located)
        else:  # B1：无轮廓、无先验
            rgb = render_slice(ct_slice, None, window, draw_contours=False)
            llm_out = llm.identify_structures(rgb)

        entry = {
            "slice": z, "anchor": s["anchor"], "anchor_zh": s["anchor_zh"],
            "silver_positions": present,          # 银标准像素位置（评估用）
            "llm": llm_out,
        }
        result["slices"].append(entry)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            from PIL import Image
            Image.fromarray(rgb).save(
                os.path.join(out_dir, f"{case_id}_z{z:04d}_{arm}.png"))

    if out_dir:
        with open(os.path.join(out_dir, f"{case_id}_{arm}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def radgenome_paths(base_dir: str, volume_name: str) -> tuple[str, str]:
    """RadGenome 容积名 -> (volume_path, mask_dir)。

    volume_name 如 valid_1011_a_1；目录结构 valid_1011/valid_1011a/valid_1011_a_1.nii.gz
    """
    parts = volume_name.split("_")          # [valid, 1011, a, 1]
    patient = f"{parts[0]}_{parts[1]}"
    sub = f"{patient}{parts[2]}"
    vol_path = os.path.join(base_dir, "valid_preprocessed", patient, sub,
                            f"{volume_name}.nii.gz")
    mask_dir = os.path.join(base_dir, "valid_anatomy_mask", f"seg_{volume_name}")
    return vol_path, mask_dir
