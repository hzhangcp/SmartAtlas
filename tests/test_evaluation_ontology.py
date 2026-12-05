"""结构本体解析与几何判定回归测试。"""

import numpy as np
from scipy import ndimage

from smartatlas.evaluate import CN_ALIAS, EN_ALIAS, resolve_name, touching_3d
from smartatlas.vocab import CANONICAL


def test_canonical_names_resolve_exactly():
    for name in CANONICAL:
        assert resolve_name(name) == [name]


def test_specific_airway_and_aorta_aliases():
    assert resolve_name("左主支气管") == ["main_bronchus_left"]
    assert resolve_name("右主支气管") == ["main_bronchus_right"]
    assert resolve_name("left main bronchus") == ["main_bronchus_left"]
    assert resolve_name("right mainstem bronchus") == ["main_bronchus_right"]
    assert resolve_name("升主动脉") == ["ascending_aorta"]
    assert resolve_name("ascending aorta") == ["ascending_aorta"]


def test_generic_aliases_remain_coarse_but_valid():
    assert resolve_name("主支气管") == ["bronchi"]
    assert len(resolve_name("肺")) == 5
    for aliases in (CN_ALIAS, EN_ALIAS):
        for keys in aliases.values():
            assert keys
            assert all(key in CANONICAL for key in keys)


def test_slice_contact_implies_volume_contact_on_synthetic_masks():
    a = np.zeros((9, 9, 9), dtype=bool)
    b = np.zeros((9, 9, 9), dtype=bool)
    a[4, 4, 4] = True
    b[4, 5, 4] = True
    contact_2d = ndimage.binary_dilation(a[:, :, 4], iterations=1) & b[:, :, 4]
    assert contact_2d.any()
    assert touching_3d(a, b, dilation_radius=1)


def test_separated_synthetic_masks_do_not_touch():
    a = np.zeros((9, 9, 9), dtype=bool)
    b = np.zeros((9, 9, 9), dtype=bool)
    a[4, 2, 4] = True
    b[4, 6, 4] = True
    assert not touching_3d(a, b, dilation_radius=1)
