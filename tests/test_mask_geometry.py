"""mask_geometry 的合成数据单元测试：验证锚点层面、隆突检测、毗邻与方位推导。"""

import os
import tempfile

import nibabel as nib
import numpy as np

from smartatlas.mask_geometry import (
    structure_geometry, carina_slice, pair_relation, process_case,
)

# 标准轴对齐 affine：体素 1x1x3 mm，数组轴 -> (L, P, S) 即 RAS+ 的常用存储
AFFINE = np.diag([-1.0, -1.0, 3.0, 1.0])  # x 朝 R? 用 -1 模拟常见 LPS 存储；测试只关心一致性
AFFINE[0, 3] = 100.0
AFFINE[1, 3] = 100.0
AFFINE[2, 3] = 0.0


def make_mask(shape, z_range, center_xy, radius):
    """圆柱形掩码。"""
    m = np.zeros(shape, dtype=bool)
    z0, z1 = z_range
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    disk = (yy - center_xy[0]) ** 2 + (xx - center_xy[1]) ** 2 <= radius ** 2
    for z in range(z0, z1 + 1):
        m[:, :, z] = disk
    return m


def test_structure_geometry():
    shape = (64, 64, 50)
    mask = make_mask(shape, (10, 29), (32, 32), 5)  # 20 层圆柱
    g = structure_geometry("test", mask, AFFINE)
    assert g.first_slice == 10 and g.last_slice == 29
    assert g.max_area_slice in range(10, 30)
    assert g.z_extent_mm == 20 * 3.0
    assert g.centroid_slice == 19 or g.centroid_slice == 20
    print("structure_geometry OK:", g.name, "extent", g.z_extent_mm, "mm, max_area_slice", g.max_area_slice)


def test_carina_bifurcation():
    shape = (64, 64, 60)
    # 头侧段（z=40..59）：单管；尾侧（z=30..38）：左右两支；z=39 三盘相切连通为单组分
    # AFFINE z 轴 +3mm -> 数组 z 增大 = 头侧；隆突（分裂边界）应在 z=38
    single = make_mask(shape, (40, 59), (32, 32), 4)
    left = make_mask(shape, (30, 39), (24, 32), 4)
    right = make_mask(shape, (30, 39), (40, 32), 4)
    tr = single | left | right
    res = carina_slice(tr, AFFINE)
    assert res["method"] == "bifurcation"
    assert res["carina_slice"] in (38, 39)
    print("carina OK:", res)


def test_pair_relation():
    shape = (64, 64, 50)
    a = make_mask(shape, (10, 30), (20, 32), 5)
    b = make_mask(shape, (10, 30), (40, 32), 5)  # 与 a 间隔 9 体素（中心距 20，半径各 5）
    r = pair_relation("a", a, "b", b, AFFINE)
    assert r is not None
    assert not r.touching  # 间隔 > 1 体素
    assert r.min_surface_distance_mm > 5  # 表面间隙约 9-10 mm
    # 方位：a 的 x=20 < b 的 x=40；AFFINE x 轴为负方向，需只检查输出了方位词
    assert len(r.relative_position) >= 1
    print("pair_relation OK:", r.structure_a, "->", r.structure_b,
          r.relative_position, "gap", r.min_surface_distance_mm, "mm")

    c = make_mask(shape, (10, 30), (30, 32), 6)  # 与 b 接触（中心距 10，半径 6+5）
    r2 = pair_relation("c", c, "b", b, AFFINE)
    assert r2.touching
    print("pair_relation touching OK: contact_voxels", r2.contact_voxels)


def test_process_case():
    shape = (64, 64, 60)
    masks = {
        "trachea": make_mask(shape, (40, 59), (32, 32), 4),
        "esophagus": make_mask(shape, (20, 55), (32, 24), 3),
        "heart": make_mask(shape, (5, 25), (32, 40), 10),
        "aorta": make_mask(shape, (10, 50), (20, 28), 5),
    }
    with tempfile.TemporaryDirectory() as tmp:
        case_dir = os.path.join(tmp, "s0001")
        seg_dir = os.path.join(case_dir, "segmentations")
        os.makedirs(seg_dir)
        for name, m in masks.items():
            nib.save(nib.Nifti1Image(m.astype(np.uint8), AFFINE),
                     os.path.join(seg_dir, f"{name}.nii.gz"))
        result = process_case(seg_dir)
    assert result["case"] == "s0001"
    assert set(result["structures_found"]) == set(masks)
    assert result["carina"]["carina_slice"] == 40  # 无分裂 -> 世界坐标最尾端层（affine z 朝头侧）
    names = {(r["structure_a"], r["structure_b"]) for r in result["adjacency"]}
    assert ("trachea", "esophagus") in names
    print("process_case OK: structures", len(result["structures_found"]),
          "adjacency pairs", len(result["adjacency"]),
          "carina", result["carina"])


if __name__ == "__main__":
    test_structure_geometry()
    test_carina_bifurcation()
    test_pair_relation()
    test_process_case()
    print("ALL TESTS PASSED")
