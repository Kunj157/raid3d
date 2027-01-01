import numpy as np

from raid3d.clip import ROOT
from raid3d.masks import keep_tracks, load, read_players, shared_frames


def test_masks_outside_the_track_are_removed():
    spec = read_players(ROOT / "demo/players.json")
    n = spec["last"] - spec["first"] + 1
    out = keep_tracks(np.ones((len(spec["players"]), n, 2, 2), bool), spec["players"], spec["first"])
    for masks, player in zip(out, spec["players"], strict=True):
        frames = np.flatnonzero(masks.any((1, 2))) + spec["first"]
        assert (frames[0], frames[-1]) == (player["first"], player["last"])


def test_the_players_file_of_the_demo_fits_its_masks():
    spec = read_players(ROOT / "demo/players.json")
    names, first, crop, masks = load(ROOT / "demo/masks.npz")
    assert names == [p["name"] for p in spec["players"]]
    assert (first, crop, masks.shape[1]) == (spec["first"], tuple(spec["crop"]), spec["last"] - first + 1)


def test_players_share_the_start_frames():
    a, b, c = {1: 0.9, 5: 0.6}, {5: 0.7, 9: 0.9}, {7: 0.8}
    assert shared_frames([a, b, c, {}]) == [5, 7]
