import cv2
import numpy as np
import pytest

from raid3d import court as C

SIZE = (1920, 1080)


def make_cam(f=1490.0, pos=(3.5, -4.0, 1.2), target=(3.5, 5.0, 0.6)):
    pos, z = np.array(pos), np.array(target) - np.array(pos)
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return C.Camera(f, cv2.Rodrigues(R)[0].ravel(), -R @ pos, SIZE)


def synthetic_lines(cam, court, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for n in C.X_NAMES + C.Y_NAMES:
        a, b = C.world_line(n, court)
        uv = cam.project(a + np.linspace(0, 1, 60)[:, None] * (b - a))
        ok = (uv > 0).all(1) & (uv < SIZE).all(1)
        if ok.sum() > 5:
            out[n] = uv[ok] + rng.normal(0, noise, (ok.sum(), 2))
    return out


def test_floor_round_trip():
    cam = make_cam()
    p = np.array([[1.0, 2.0, 0], [5.0, 9.0, 0]])
    assert np.allclose(cam.pixel_to_floor(cam.project(p)), p[:, :2], atol=1e-6)


@pytest.mark.parametrize("court", list(C.COURTS))
def test_calibration_recovers_camera(court):
    cam = make_cam()
    got = C.calibrate(synthetic_lines(cam, court, noise=0.5), SIZE, court)
    assert abs(got.f - cam.f) / cam.f < 0.02
    assert np.linalg.norm(got.position - cam.position) < 0.1


def test_wrong_court_has_larger_error():
    lines = synthetic_lines(make_cam(), "men_13x10", noise=0.5)
    err = {}
    for c in C.COURTS:
        r = C.line_residuals(C.calibrate(lines, SIZE, c), lines, c)
        err[c] = np.sqrt(np.mean(np.concatenate(list(r.values())) ** 2))
    assert err["women_12x8"] > 4 * err["men_13x10"]


def test_pose_ignores_hidden_line_and_keeps_position():
    cam = make_cam()
    lines = synthetic_lines(cam, "men_13x10", noise=0.5)
    lines["bonus"] = lines["bonus"] + [25, 0]  # a person was measured, not the line
    start = C.Camera(cam.f, cam.rvec + 0.004, cam.tvec, SIZE)
    got = C.refine_pose(start, lines, "men_13x10", cam.position)
    assert np.linalg.norm(got.position - cam.position) < 0.06
    p = np.array([[2.0, 5.0, 0], [5.0, 3.0, 0]])
    assert np.abs(got.project(p) - cam.project(p)).max() < 4
