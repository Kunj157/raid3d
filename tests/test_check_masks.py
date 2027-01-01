import numpy as np

from raid3d.check_masks import jumps, overlaps


def blank():
    return np.zeros((2, 3, 100, 100), bool)


def test_shared_mask_is_found():
    m = blank()
    m[0, :, 10:40, 10:40] = True
    m[1, :, 60:90, 60:90] = True
    assert overlaps(m) == []
    m[1, 2] = m[0, 2]
    assert [(i, a, b) for i, a, b, _ in overlaps(m)] == [(2, 0, 1)]


def test_jump_is_found():
    m = blank()
    m[0, :2, 0:30, 0:30] = True
    m[0, 2, 70:100, 70:100] = True
    assert [(i, p) for i, p, _ in jumps(m)] == [(2, 0)]
