import numpy as np
import pytest

from raid3d.clip import ROOT, load_cameras
from raid3d.players import (
    combine,
    covered,
    crop_around,
    crowded,
    finish,
    group,
    holds_two,
    iou,
    no_doubles,
    on_court,
    pieces,
    read,
    start,
)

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


def follow(spec, boxes):
    """A stand-in for SAM 2: the whole box of the person in each frame. boxes[f][k] is person k."""
    x, y, w, h = spec["crop"]
    out = np.zeros((len(spec["players"]), len(FRAMES), h, w), bool)
    for m, p in zip(out, spec["players"], strict=True):
        ((f0, box),) = p["boxes"].items()
        k = int(iou(np.array([box], float), boxes[f0])[0].argmax())
        for i, f in enumerate(FRAMES):
            x0, y0, x1, y1 = np.maximum(boxes[f][k, :4] - [x, y, x, y], 0).astype(int)
            m[i, y0:y1, x0:x1] = True
    return np.packbits(out, axis=-1)


@pytest.fixture(scope="module")
def result():
    """The raider is hidden from the detector for 10 frames, so the raider has two pieces."""
    pictures, people = video(RAID)
    cams = {f: CAMS[f] for f in FRAMES}
    found = {f: np.delete(b, 2, 0) if 135 <= f < 145 else b for f, b in people.items()}
    boxes, colors = read(pictures, found, cams, COURT)
    begin = start(boxes, colors, cams, COURT)
    return begin, *finish(begin, follow(begin, people), boxes, colors, cams, COURT)


@pytest.fixture(scope="module")
def spec(result):
    return result[1]


def test_pieces_of_one_player_become_one(result):
    begin, spec, masks = result
    assert len(begin["players"]) == 4 and len(spec["players"]) == 3
    raider = spec["players"][0]
    assert (raider["first"], raider["last"], len(raider["boxes"])) == (120, 159, 2)
    assert masks.shape[0] == 3 and masks[0].any((1, 2)).all()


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


def test_double_boxes_go_away():
    boxes = np.array([[0, 0, 10, 20, 0.5], [0, 1, 10, 20, 0.9], [30, 0, 40, 20, 0.4]])
    assert no_doubles(boxes)[:, 4].tolist() == [0.9, 0.4]


def test_a_piece_ends_when_two_people_cross():
    _, boxes = video([(RED, lambda t: (1.0 + 4 * t, 4.0)), (RED, lambda t: (5.0 - 4 * t, 4.4))])
    colors = {f: np.full((2, 3), 20.0) for f in FRAMES}
    found = pieces(boxes, colors, {f: CAMS[f] for f in FRAMES})
    assert len(found) == 4
    assert all(len(set(t.values())) == 1 for t in found)


def blocks(*columns):
    """One mask of 8 x 80 pixels for each frame: a block of 2 bytes at this column, or None for nothing."""
    out = np.zeros((len(columns), 8, 10), np.uint8)
    for m, c in zip(out, columns, strict=True):
        if c is not None:
            m[:, c : c + 2] = 255
    return out


def test_starts_join_only_if_each_one_reaches_the_other():
    a = blocks(0, 0, 0, 0)
    b = blocks(0, 0, 0, 0)
    c = blocks(6, 6, 0, 0)  # jumps to the first person, who does not reach c
    assert sorted(map(sorted, group([0, 3, 0], np.stack([a, b, c])))) == [[0, 1], [2]]


def test_a_jump_after_the_last_start_ends_the_track():
    mask, far = combine([0], [1], blocks(0, 0, 0, 6, 6)[None])
    assert mask.any((1, 2)).tolist() == [True, True, True, False, False]
    assert far.tolist() == [1, 0, 1, 2, 3]


def test_a_player_is_hidden_where_two_starts_do_not_agree():
    masks = np.stack([blocks(0, 0, 4, 2, 2), blocks(0, 0, 6, 2, 2)])
    mask, _ = combine([0, 1], [0, 4], masks)
    assert mask.any((1, 2)).tolist() == [True, True, False, True, True]


def test_a_mask_with_two_people_is_found():
    left, right = blocks(0, 0, 0, 0, 0, 0, 0, 0, 0), blocks(*[6] * 9)
    assert holds_two(np.stack([left, right, left | right, left])).tolist() == [False, False, True, False]


def test_a_box_near_another_person_is_crowded():
    boxes = np.array([[0, 0, 10, 20], [5, 0, 15, 20], [40, 0, 50, 20.0]])
    assert crowded(boxes) == pytest.approx([0.5, 0.5, 0])
