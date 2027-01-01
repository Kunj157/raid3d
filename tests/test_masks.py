import numpy as np

from raid3d.masks import FIRST, LAST, PLAYERS, TRACKS, keep_tracks


def test_masks_outside_the_track_are_removed():
    n = LAST - FIRST + 1
    out = keep_tracks(np.ones((len(PLAYERS), n, 2, 2), bool))
    for p, name in enumerate(PLAYERS):
        frames = np.flatnonzero(out[p].any((1, 2))) + FIRST
        assert (frames[0], frames[-1]) == TRACKS[name]
