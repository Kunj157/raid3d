import numpy as np
import pytest

from raid3d.clip import ROOT, load_cameras
from raid3d.players import covered, crop_around, find, iou, join, link, on_court

COURT, CAMS = load_cameras(ROOT / "demo/cameras.json")
FRAMES = range(120, 160)
RED, BLUE, WHITE = (40, 30, 140), (120, 60, 20), (230, 230, 230)


def person(cam, x, y, score=0.9):
    """Box of a person of 1.7 m who stands at this place on the floor."""
    (u, v1), (_, v0) = cam.project(np.array([[x, y, 0], [x, y, 1.7]], float))
    half = 0.2 * (v1 - v0)
    return [u - half, v0, u + half, v1, score]


def video(people):
    """Pictures and boxes. people: (colour, place in each frame as a function of 0 to 1)."""
    pictures, boxes = {}, {}
    for f in FRAMES:
        t = (f - FRAMES[0]) / (len(FRAMES) - 1)
        b = np.array([person(CAMS[f], *at(t)) for _, at in people])
        im = np.zeros((1080, 1920, 3), np.uint8)
        for k in np.argsort(b[:, 3]):  # near people cover far people
            x0, y0, x1, y1 = np.clip(b[k, :4], 0, 1919).astype(int)
            im[y0:y1, x0:x1] = people[k][0]
        pictures[f], boxes[f] = im, b
    return pictures, boxes


RAID = [
    (RED, lambda t: (2.0, 4.0)),
    (RED, lambda t: (4.5, 3.0 + t / 2)),
    (BLUE, lambda t: (3.2 - t, 7.0 - 2 * t)),
    (WHITE, lambda t: (4.0, 12.0)),  # a spectator behind the far side line
]


@pytest.fixture(scope="module")
def spec():
    pictures, boxes = video(RAID)
    return find(pictures, boxes, {f: CAMS[f] for f in FRAMES}, COURT)


def test_the_other_shirt_that_moves_is_the_raider(spec):
    assert [p["name"] for p in spec["players"]] == ["raider", "defender_1", "defender_2"]
    raider = spec["players"][0]
    for f, box in raider["boxes"].items():
        t = (f - FRAMES[0]) / (len(FRAMES) - 1)
        assert np.allclose(box, person(CAMS[f], *RAID[2][1](t))[:4], atol=2)


def test_the_crop_holds_every_start_box(spec):
    x, y, w, h = spec["crop"]
    boxes = np.array([b for p in spec["players"] for b in p["boxes"].values()])
    assert (boxes[:, :2] >= [x, y]).all() and (boxes[:, 2:] <= [x + w, y + h]).all()


def test_the_crop_stays_in_the_picture():
    x, y, w, h = crop_around(np.array([[0, 0, 1900, 1070.0]]), (1920, 1080))
    assert (x, y, w, h) == (0, 0, 1920, 1080)


def test_only_people_on_the_court_stay():
    cam = CAMS[150]
    boxes = np.array([person(cam, 3, 5), person(cam, 3, 11.5), person(cam, -2, 5)])
    assert on_court(boxes, cam, COURT).tolist() == [True, False, False]


def test_a_nearer_person_covers_a_farther_one():
    boxes = np.array([[0, 0, 10, 20], [5, 0, 15, 22.0]])
    assert covered(boxes) == pytest.approx([0.5, 0])
    assert iou(boxes, boxes)[0, 1] == pytest.approx(100 / 320)


def test_a_hidden_player_keeps_the_track():
    _, boxes = video(RAID[:3])
    cams = {f: CAMS[f] for f in FRAMES}
    for f in range(135, 145):
        boxes[f] = np.delete(boxes[f], 2, 0)
    shirts = np.array([[20, 165, 145], [20, 165, 145], [10, 125, 110.0]])
    colors = {f: shirts[: len(boxes[f])] for f in FRAMES}
    tracks = join(link(boxes, colors, cams), boxes, colors, cams, 30.0)
    raider = [t for t in tracks if t.get(120) == 2]
    assert len(tracks) == 3 and max(raider[0]) == 159 and 140 not in raider[0]
