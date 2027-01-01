import numpy as np

from raid3d.clip_sheet import clear_players, head_vertices, hide_background, hide_heads


def noise():
    return np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8)


def test_head_loses_its_detail_and_the_rest_stays():
    im = noise()
    out = hide_heads(im, [(80, 60, 20), (-50, 10, 5)])
    assert out[50:70, 70:90].std() < 0.3 * im[50:70, 70:90].std()
    assert (out[:, :50] == im[:, :50]).all()


def test_background_is_blurred_but_not_the_players():
    im = noise()
    players = np.zeros((120, 160), bool)
    players[20:50, 60:90] = True
    out = hide_background(im, np.full(160, 60.0), players)
    assert (out[players] == im[players]).all()
    assert (out[60:] == im[60:]).all()
    assert out[:20].std() < 0.3 * im[:20].std()


def test_head_is_the_part_that_is_almost_always_on_top():
    z = np.tile(np.linspace(0, 1.6, 17), (1, 10, 1))  # one player, 10 frames, one vertex each 10 cm
    z[0, 0, 0] = 2.0  # in one frame a hand is over the head
    positions = np.stack([z * 0, z * 0, z], -1)
    assert np.flatnonzero(head_vertices(positions, np.ones((1, 10), bool))).tolist() == [14, 15, 16]


def test_a_mostly_hidden_or_absent_player_is_not_clear():
    masks = np.zeros((1, 5, 10, 10), bool)
    masks[0, :3] = True
    masks[0, 3, :3] = True  # 30 % of the usual size
    masks[0, 4] = True
    present = np.array([[1, 1, 1, 1, 0]], bool)
    assert clear_players(masks, present).tolist() == [[True, True, True, False, False]]
