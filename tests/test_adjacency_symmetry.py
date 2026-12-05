import numpy as np

from smartatlas.evaluate import touching_3d


def test_default_dilation_contact_is_symmetric_for_asymmetric_masks():
    a = np.zeros((5, 5, 5), dtype=bool)
    b = np.zeros_like(a)
    a[1:3, 1, 1] = True
    b[3, 1:4, 1] = True
    assert touching_3d(a, b) == touching_3d(b, a)
    assert touching_3d(a, b)


def test_default_dilation_noncontact_is_symmetric():
    a = np.zeros((6, 6, 6), dtype=bool)
    b = np.zeros_like(a)
    a[0, 0, 0] = True
    b[4, 4, 4] = True
    assert not touching_3d(a, b)
    assert touching_3d(a, b) == touching_3d(b, a)
