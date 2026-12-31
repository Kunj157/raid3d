"""Court geometry and camera calibration from painted lines.

World frame: X runs from the end line to the mid line, Y from the near side line
to the far side line, Z is up. All values are metres.
"""

import contextlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

# Half court: end line, bonus line, baulk line, mid line / side lines and lobby lines.
COURTS = {
    "men_13x10": {"x": (0.0, 1.75, 2.75, 6.5), "y": (0.0, 1.0, 9.0, 10.0)},
    "women_12x8": {"x": (0.0, 2.0, 3.0, 6.0), "y": (0.0, 1.0, 7.0, 8.0)},
}
X_NAMES = ("end", "bonus", "baulk", "mid")
Y_NAMES = ("side_near", "lobby_near", "lobby_far", "side_far")


@dataclass
class Camera:
    f: float
    rvec: np.ndarray
    tvec: np.ndarray
    size: tuple  # width, height

    @property
    def K(self):
        w, h = self.size
        return np.array([[self.f, 0, w / 2], [0, self.f, h / 2], [0, 0, 1.0]])

    @property
    def R(self):
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    @property
    def position(self):
        return -self.R.T @ np.asarray(self.tvec, float)

    def project(self, pts):
        cam = np.asarray(pts, float) @ self.R.T + self.tvec
        return cam[:, :2] / cam[:, 2:3] * self.f + np.array(self.size) / 2

    @property
    def floor_H(self):
        """Homography from floor metres (X, Y) to pixels."""
        R = self.R
        return self.K @ np.c_[R[:, 0], R[:, 1], self.tvec]

    def pixel_to_floor(self, uv):
        q = np.c_[np.asarray(uv, float), np.ones(len(uv))] @ np.linalg.inv(self.floor_H).T
        return q[:, :2] / q[:, 2:]

    def cam_to_world(self, pts):
        return (np.asarray(pts, float) - self.tvec) @ self.R


def measure_line(gray, p, q, half=8, n=80, min_contrast=25):
    """Sub-pixel centres of a bright painted line near the segment p-q."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    nrm = np.array([-d[1], d[0]])
    s = np.arange(-half, half + 0.25, 0.25)
    centres = p + np.linspace(0, 1, n)[:, None] * (q - p)
    xy = (centres[:, None] + s[None, :, None] * nrm).astype(np.float32)
    prof = cv2.remap(gray, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR).astype(np.float32)
    smooth = cv2.GaussianBlur(prof, (9, 1), 0)
    pts = []
    for c, v, sm in zip(centres, prof, smooth, strict=True):
        base = np.median(v)
        if v.max() - base < min_contrast:
            continue
        k = int(np.argmax(sm))
        lo, hi = max(0, k - 10), k + 11
        w = np.clip(v[lo:hi] - base, 0, None) + 1e-6
        pts.append(c + nrm * np.average(s[lo:hi], weights=w))
    pts = np.array(pts).reshape(-1, 2)
    if len(pts) < 5:
        raise ValueError(f"too few line points between {p} and {q}")
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    dist = np.abs((pts - [x0, y0]) @ [-vy, vx])
    return pts[dist < max(1.0, 3 * np.median(dist))]


def world_line(name, court):
    c = COURTS[court]
    if name in X_NAMES:
        x = c["x"][X_NAMES.index(name)]
        return np.array([[x, c["y"][0], 0], [x, c["y"][-1], 0]])
    y = c["y"][Y_NAMES.index(name)]
    return np.array([[c["x"][0], y, 0], [c["x"][-1], y, 0]])


def _intersect(a, b):
    la, lb = (cv2.fitLine(p.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel() for p in (a, b))
    m = np.array([[la[0], -lb[0]], [la[1], -lb[1]]])
    t = np.linalg.solve(m, [lb[2] - la[2], lb[3] - la[3]])
    return np.array([la[2] + t[0] * la[0], la[3] + t[0] * la[1]])


def line_residuals(cam, lines, court):
    """Pixel distance of each measured point to its projected court line."""
    Hinv_t = np.linalg.inv(cam.floor_H).T
    out = {}
    for name, pts in lines.items():
        a, b = world_line(name, court)[:, :2]
        w = np.cross([*a, 1.0], [*b, 1.0])
        line = Hinv_t @ w
        out[name] = (pts @ line[:2] + line[2]) / np.hypot(*line[:2])
    return out


def _weighted(cam, lines, court):
    # Every line has the same total weight, so long lines do not win.
    return np.concatenate([v / np.sqrt(len(v)) for v in line_residuals(cam, lines, court).values()])


def calibrate(lines, size, court):
    """Solve focal length and pose. Starts from line crossings, then fits all points."""
    c = COURTS[court]
    obj, img = [], []
    for xn in (n for n in X_NAMES if n in lines):
        for yn in (n for n in Y_NAMES if n in lines):
            obj.append([c["x"][X_NAMES.index(xn)], c["y"][Y_NAMES.index(yn)], 0])
            img.append(_intersect(lines[xn], lines[yn]))
    obj, img = np.array(obj, float), np.array(img, float)

    def cam_of(p):
        return Camera(p[0] * 1000, p[1:4], p[4:7], size)

    best = None
    for f0 in np.array([0.7, 1.0, 1.5]) * size[0]:
        K = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1.0]])
        ok, r, t = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        s = least_squares(
            lambda p: _weighted(cam_of(p), lines, court),
            np.concatenate([[f0 / 1000], r.ravel(), t.ravel()]),
            loss="soft_l1",
            x_scale="jac",
        )
        if best is None or s.cost < best[0]:
            best = (s.cost, cam_of(s.x))
    return best[1]


def refine_pose(cam, lines, court, home, sigma_m=0.02):
    """Fit the pose of one frame. The camera stays near its home position (metres)."""

    def cam_of(p):
        return Camera(cam.f, p[:3], p[3:], cam.size)

    def res(p):
        c = cam_of(p)
        r = _weighted(c, lines, court) * 3
        # Robust for line points (people hide lines), but not for the position:
        # with a robust position term one bad frame could move the camera freely.
        r = np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r**2) - 1))
        return np.concatenate([r, (c.position - home) / sigma_m])

    s = least_squares(res, np.concatenate([np.ravel(cam.rvec), np.ravel(cam.tvec)]), x_scale="jac")
    return cam_of(s.x)


def measure_visible(gray, cam, court, half=8):
    """Find all painted lines again, starting from a predicted camera."""
    w, h = cam.size
    out = {}
    for name in X_NAMES + Y_NAMES:
        a, b = world_line(name, court)
        seg = a + np.linspace(0, 1, 400)[:, None] * (b - a)
        seg = seg[seg @ cam.R.T[:, 2] + cam.tvec[2] > 0.3]
        uv = cam.project(seg)
        uv = uv[(uv[:, 0] > 10) & (uv[:, 0] < w - 10) & (uv[:, 1] > 10) & (uv[:, 1] < h - 10)]
        if len(uv) < 10 or np.linalg.norm(uv[-1] - uv[0]) < 80:
            continue
        far = name.endswith("far")
        with contextlib.suppress(ValueError):  # fully hidden in this frame
            out[name] = measure_line(
                gray, uv[0], uv[-1], half=3 if far else half, min_contrast=5 if far else 25
            )
    return out


def draw_court(img, cam, court, color=(0, 0, 255), thick=1):
    for name in X_NAMES + Y_NAMES:
        a, b = world_line(name, court)
        seg = a + np.linspace(0, 1, 100)[:, None] * (b - a)
        depth = seg @ cam.R.T[:, 2] + cam.tvec[2]
        uv = cam.project(seg[depth > 0.3])
        cv2.polylines(img, [np.round(uv * 8).astype(np.int32)], False, color, thick, cv2.LINE_AA, 3)
    return img
