import numpy as np

from raid3d.bodies import boxes_from_masks, clear_view, frame_file, full_masks, save_atomic


def test_box_goes_around_the_mask():
    m = np.zeros((2, 100, 200), bool)
    m[0, 20:40, 50:90] = True
    b = boxes_from_masks(m, margin=0.1)
    assert np.allclose(b[0], [46, 18, 94, 42])
    assert np.isnan(b[1]).all()


def test_masks_go_back_to_the_full_picture():
    m = np.ones((1, 2, 3), bool)
    big = full_masks(m, (4, 5, 3, 2), (10, 8))
    assert big.shape == (1, 8, 10)
    assert big[0, 5:7, 4:7].all()
    assert big.sum() == 6


def test_no_half_file_stays(tmp_path):
    p = frame_file(tmp_path, 7)
    save_atomic(p, a=np.arange(3))
    assert p.name == "00007.npz"
    assert np.load(p)["a"].tolist() == [0, 1, 2]
    assert [f.name for f in tmp_path.iterdir()] == ["00007.npz"]


def test_covered_player_gets_no_body():
    m = np.zeros((2, 5, 100, 100), bool)
    m[0, :, :50, :50] = True
    m[0, 2, :, 10:] = False  # another player covers most of the body
    assert clear_view(m).tolist() == [[True, True, False, True, True], [False] * 5]
