import cv2
import numpy as np
import pytest
from test_court import SIZE, make_cam

from raid3d import court as C
from raid3d.find_court import find_camera, long_lines, ridges, vote, wall_rows


def picture(cam, court, seed=0):
    """A mat with painted lines of 5 cm, a bright wall edge, people who hide lines, and noise."""
    rng = np.random.default_rng(seed)
    im = np.full((SIZE[1], SIZE[0]), 90, np.uint8)
    im[:400] = 130
    cv2.line(im, (200, 150), (1500, 190), 230, 6)
    for name in C.X_NAMES + C.Y_NAMES:
        a, b = C.world_line(name, court)
        side = np.array([0.025, 0, 0]) if name in C.X_NAMES else np.array([0, 0.025, 0])
        cv2.fillPoly(
            im, [np.round(cam.project([a - side, b - side, b + side, a + side])).astype(np.int32)], 220
        )
    for _ in range(4):
        x = int(rng.integers(200, 1700))
        cv2.rectangle(im, (x, 450), (x + 90, 900), 40, -1)
    return np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)


def test_long_lines_finds_a_line_once():
    im = np.full((1080, 1920), 90, np.uint8)
    cv2.line(im, (100, 800), (800, 850), 230, 6)
    cv2.line(im, (900, 857), (1800, 921), 230, 6)  # the same line behind a person
    assert len(long_lines(ridges(im))) == 1


@pytest.mark.parametrize(
    ("court", "target"), [("men_13x10", (3.5, 5.0, 0.3)), ("women_12x8", (3.0, 4.0, 0.3))]
)
def test_finds_the_camera_without_a_hint(court, target):
    cam = make_cam(pos=(3.5, -5.0, 2.0), target=target)
    got, lines, _ = find_camera(picture(cam, court), court)
    floor = np.array([[1.0, 1, 0], [6, 1, 0], [3, 5, 0]])
    uv = cam.project(floor)
    assert np.abs(got.pixel_to_floor(uv) - floor[:, :2]).max() < 0.1
    assert len(lines) >= 6


def test_no_lines_gives_nothing():
    assert find_camera(np.full((1080, 1920), 90, np.uint8), "men_13x10") is None


def test_the_vote_ignores_a_wrong_camera():
    def found(f, x, points):
        return make_cam(f=f, pos=(x, -4.0, 1.2), target=(x, 5.0, 0.6)), {}, points

    views = {10: found(1490, 3.5, 100), 20: found(1250, 6.0, 900), 30: found(1500, 3.6, 90), 40: None}
    views[50] = found(1510, 3.5, 95)
    key, cam, _, votes = vote(views)
    assert (key, cam.f, votes) == (30, 1500, 3)
    assert vote({1: None}) is None


def test_the_wall_starts_above_the_people():
    cam = make_cam()
    head = cam.project(np.array([[3.5, 10.0, 1.9]]))[0, 1]
    assert 0 < wall_rows(cam, "men_13x10") < head
