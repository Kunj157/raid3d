import numpy as np

from raid3d.clip_sheet import hide_background, hide_heads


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
