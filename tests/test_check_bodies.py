import numpy as np

from raid3d.check_bodies import body_mask


def test_body_mask_uses_the_camera():
    K = np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]])
    square = np.array([[-0.1, -0.1, 1], [0.1, -0.1, 1], [0.1, 0.1, 1], [-0.1, 0.1, 1]])
    m = body_mask(square, np.array([[0, 1, 2], [0, 2, 3]]), K, (20, 20, 60, 60))
    ys, xs = np.nonzero(m)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (20, 40, 20, 40)
