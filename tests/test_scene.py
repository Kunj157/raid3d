import base64
import gzip
import json

import cv2
import numpy as np
import pytest
from make_golden import GOLDEN, small_scene

from raid3d import scene
from raid3d.court import Camera


def camera(pos=(3.5, -4.0, 1.2), target=(3.5, 5.0, 0.6)):
    pos, z = np.array(pos), np.array(target) - np.array(pos)
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return Camera(1490.0, cv2.Rodrigues(R)[0].ravel(), -R @ pos, (1920, 1080))


def body(height=1.7, n=400, seed=1):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-1, 1, (n, 3)) * [0.25, 0.15, 0.5] + [0, 0, 0.5]
    v[0], v[1] = [0, 0, 0], [0, 0, 1]
    return v * [1, 1, height]


def walk(n=60, wrong=0.8, jump=(), noise=0.0):
    """A person walks. The model gives a body that is too small and too near."""
    cam = camera()
    path = np.stack([np.linspace(2, 5, n), np.linspace(3, 7, n), np.zeros(n)], 1)
    truth = body()[None] + path[:, None]
    truth[list(jump), :, 2] += 0.25
    rng = np.random.default_rng(0)
    cam_v = np.stack([(t @ cam.R.T + cam.tvec) * wrong * (1 + rng.normal(0, noise)) for t in truth])
    return truth, cam_v, [cam] * n


def test_size_and_place_are_corrected_from_the_floor():
    truth, cam_v, cams = walk(noise=0.03)
    out, usable, scale, _ = scene.place(cam_v, np.ones(60, bool), cams)
    assert usable.all()
    assert scale == pytest.approx(1 / 0.8, rel=0.05)
    assert np.linalg.norm(out.mean(1) - truth.mean(1), axis=1).max() < 0.35
    assert np.abs(out[:, :, 2].min(1)).max() < 1e-6


def test_a_jump_does_not_move_the_player_away():
    truth, cam_v, cams = walk(jump=range(28, 33))
    out, _, _, lift = scene.place(cam_v, np.ones(60, bool), cams)
    assert np.linalg.norm(out[30].mean(0)[:2] - truth[30].mean(0)[:2]) < 0.35
    assert lift[30] > 0.1
    assert lift[:20].max() == 0


def test_short_gap_is_filled_and_long_gap_is_not():
    truth, cam_v, cams = walk()
    seen = np.ones(60, bool)
    seen[10:15] = seen[30:50] = False
    out, usable, _, _ = scene.place(cam_v, seen, cams)
    assert usable[10:15].all()
    assert not usable[30:50].any()
    assert np.linalg.norm(out[12].mean(0) - truth[12].mean(0)) < 0.35


def test_one_wrong_body_is_removed():
    _, cam_v, _ = walk()
    form = cam_v - cam_v.mean(1, keepdims=True)
    form[20] = form[20][:, [1, 0, 2]] * 2
    keep = scene.drop_jumps(form, np.ones(60, bool))
    assert not keep[20]
    assert keep.sum() >= 57


def test_scene_file_round_trip(tmp_path):
    meta, p = small_scene()
    seen = np.random.default_rng(1).integers(0, 255, p.shape[:3], np.uint8)
    scene.write_scene(tmp_path / "s", meta, p, seen)
    got, q, s = scene.read_scene(tmp_path / "s")
    corners, same = np.array(meta["faces"]), np.array(got["faces"])  # the file has its own vertex order
    assert np.abs(q[:, :, same] - p[:, :, corners]).max() <= 0.00051
    assert (s[:, :, same] == seen[:, :, corners]).all()


def test_the_order_of_a_written_file_does_not_change_again():
    meta, _ = small_scene()
    order, _ = scene.chain_of_neighbours(meta["faces"], 6)
    faces = np.argsort(order)[meta["faces"]]
    assert scene.chain_of_neighbours(faces, 6)[0].tolist() == list(range(6))


def test_both_readers_use_the_same_format(tmp_path):
    golden = json.loads(GOLDEN.read_text())
    (tmp_path / "s").write_bytes(base64.b64decode(golden["file"]))
    meta, p, seen = scene.read_scene(tmp_path / "s")
    assert meta["faces"] == golden["faces"]
    assert np.allclose(p.ravel(), golden["positions"])
    assert seen.ravel().tolist() == golden["seen"]
    # The writer still makes this file. If you changed the format, run tests/make_golden.py.
    scene.write_scene(tmp_path / "t", meta, p, seen)
    again = scene.read_scene(tmp_path / "t")
    assert np.allclose(again[1][:, :, again[0]["faces"]], p[:, :, meta["faces"]])
    assert (
        gzip.decompress((tmp_path / "t").read_bytes())[:8]
        == gzip.decompress((tmp_path / "s").read_bytes())[:8]
    )


def test_another_file_is_refused(tmp_path):
    (tmp_path / "s").write_bytes(gzip.compress(b"RAID3D01" + bytes(20)))
    with pytest.raises(ValueError, match="not a scene file of this version"):
        scene.read_scene(tmp_path / "s")
