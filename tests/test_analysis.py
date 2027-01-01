import numpy as np
import pytest

from raid3d import analysis
from raid3d.clip import ROOT
from raid3d.court import COURTS
from raid3d.scene import read_scene

FPS = 30.0
COURT = {k: list(v) for k, v in COURTS["men_13x10"].items()}


def box(x=0.3, y=0.2, z=1.6):
    """A closed box on the floor with outward faces and points every 10 cm."""
    verts, faces = [], []
    for axis in range(3):
        for side in (-1, 1):
            size = [x, y, z]
            u, v = [a for a in range(3) if a != axis]
            nu, nv = (max(round(size[a] / 0.1), 1) + 1 for a in (u, v))
            start = len(verts)
            for i in range(nu):
                for j in range(nv):
                    p = [0.0, 0.0, 0.0]
                    p[axis] = side * size[axis] / 2
                    p[u], p[v] = (i / (nu - 1) - 0.5) * size[u], (j / (nv - 1) - 0.5) * size[v]
                    p[2] += z / 2
                    verts.append(p)
            flip = (side > 0) == (axis == 1)
            for i in range(nu - 1):
                for j in range(nv - 1):
                    a, b = start + i * nv + j, start + (i + 1) * nv + j
                    for t in ([a, b, b + 1], [a, b + 1, a + 1]):
                        faces.append(t[::-1] if flip else t)
    return np.array(verts), np.array(faces)


def raid(paths, visible=None):
    """A scene where the raider is the first box. paths: [players, frames, 2] on the floor."""
    verts, faces = box()
    paths = np.asarray(paths, float)
    k, n = paths.shape[:2]
    positions = np.tile(verts, (k, n, 1, 1))
    positions[..., :2] += paths[:, :, None]
    apart = [
        [analysis.cKDTree(positions[0, f]).query(positions[i, f])[0].min() for i in range(1, k)]
        for f in range(n)
    ]
    people = [
        {
            "name": "raider" if i == 0 else f"defender_{i}",
            "role": "raider" if i == 0 else "defender",
            "present": [1] * n,
            "visible": [1.0] * n if visible is None else list(visible[i]),
        }
        for i in range(k)
    ]
    meta = {
        "court": COURT,
        "fps": FPS,
        "frames": n,
        "faces": faces.ravel().tolist(),
        "players": people,
        "gap": [min(a) for a in apart],
        "gapPlayer": [int(np.argmin(a)) + 1 for a in apart],
    }
    return meta, positions


def still(x, y, n):
    return np.tile([float(x), float(y)], (n, 1))


def there_and_back(n=80):
    """2 m towards the end line, a short stop, and back to the mid line."""
    x = np.r_[np.linspace(5, 2, 35), np.full(5, 2.0), np.linspace(2, 5, n - 40)]
    return np.stack([x, np.full(n, 5.0)], 1)


def test_faces_of_the_box_look_outward():
    v, f = box()
    assert ((v - [0, 0, 0.8]) * analysis.normals(v, f)).sum(1).min() > 0


def test_speed_and_turn_of_the_raider():
    a = analysis.analyse(*raid([there_and_back(), still(1, 1, 80)]))
    assert a["speed"][15] == pytest.approx(3 / 34 * FPS, abs=0.1)
    (turn,) = [m for m in a["moments"] if m["kind"] == "turn"]
    assert 33 <= turn["frame"] <= 41
    assert a["lines"]["pastBaulk"] == pytest.approx(2.75 - (2 - 0.15), abs=0.02)
    assert a["hold"] is None


def test_a_speed_is_left_out_when_the_player_is_hidden():
    visible = np.ones((2, 80))
    visible[0, 20:24] = 0.1
    a = analysis.analyse(*raid([there_and_back(), still(1, 1, 80)], visible))
    assert a["speed"][14] is not None
    assert all(s is None for s in a["speed"][15:29])
    assert a["speed"][29] is not None


def test_the_hold_and_the_closing_speed():
    n = 60
    raider, catcher = still(3, 5, n), still(3, 5, n)
    raider[:, 0] = np.r_[np.linspace(1, 3, 40), np.full(20, 3.0)]
    catcher[:, 0] = np.r_[np.linspace(4.32, 3.32, 40), np.full(20, 3.32)]  # 2 cm between the boxes
    a = analysis.analyse(*raid([raider, catcher]))
    h = a["hold"]
    assert h["player"] == 1
    assert h["closing"] == pytest.approx(3 / 39 * FPS, abs=0.1)
    verts, _ = box()
    touched = verts[h["vertices"][-1]]
    assert len(touched) > 20
    assert touched[:, 0].min() > 0.05  # only the side that looks at the catcher
    assert a["wayHome"][h["first"]] is None


def test_two_defenders_who_hold_each_other():
    n = 40
    a = analysis.analyse(*raid([still(6, 8, n), still(2, 5, n), still(2.35, 5, n), still(2, 2, n)]))
    (chain,) = [m for m in a["moments"] if m["kind"] == "chain"]
    assert chain["text"] == "Defender 1 and defender 2 hold each other"


def test_open_part_of_the_mid_line():
    raider = np.array([5.0, 5.0])
    assert analysis.open_line(raider, [], COURT) == pytest.approx(8)
    assert analysis.open_line(raider, [np.array([6.0, 5.0])], COURT) < 4
    assert analysis.open_line(raider, [np.array([5.0, 7.0])], COURT) == pytest.approx(5, abs=0.06)
    assert analysis.open_line(np.array([2.0, 5.0]), [np.array([4.0, 5.0])], COURT) == 0


def test_a_player_who_comes_back_does_not_run_over_the_gap():
    ground = np.zeros((60, 2))
    ground[:20], ground[40:] = [1, 1], [5, 5]
    present = np.r_[np.ones(20, bool), np.zeros(20, bool), np.ones(20, bool)]
    assert analysis.distance(ground, present) == pytest.approx(0, abs=1e-6)
    assert np.abs(analysis.velocity(ground, present, FPS)).max() == 0


def test_a_speed_that_is_not_sure_does_not_change_the_way_home():
    visible = np.ones((2, 80))
    visible[0, 5:30] = 0.1
    meta, positions = raid([there_and_back(), still(1, 1, 80)], visible)
    a = analysis.analyse(meta, positions)
    assert a["ahead"][0][17][0] == pytest.approx(positions[0, 17, :, 0].mean(), abs=0.02)
    assert a["ahead"][0][55][0] > positions[0, 55, :, 0].mean() + 0.5


def test_names():
    names = ["raider", "defender_7", "defender_left", "defender_catcher"]
    assert [analysis.label(n) for n in names] == ["Raider", "Defender 7", "Left defender", "Catcher"]


def test_the_demo_has_the_result_of_this_code():
    meta, positions, _ = read_scene(ROOT / "web/public/raid.scene")
    assert analysis.analyse(meta, positions) == meta["analysis"]
