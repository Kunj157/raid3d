"""Find the court lines in a picture without a hint, and the camera that fits them.

1. Painted lines are thin and bright. Hough finds the long ones.
2. Two lines across the court and two lines along it give a camera for each way to name them.
   Square pixels, equal metres in both directions and a camera above the floor leave few ways.
3. The camera whose whole court lies on bright lines wins. Then all lines are measured again.
"""

from itertools import combinations, permutations

import cv2
import numpy as np

from . import court as C

LINES = 16  # longest lines that we use
MIN_RIDGE = 22  # a line is brighter than its two sides by this much
SAMPLES = 60  # points on each court line for the score
HEIGHT = (0.4, 12.0)  # metres, possible heights of the camera
FOCAL = (0.5, 4.0)  # focal length, in widths of the picture
RATIO = 1.15  # a metre across the court may differ from a metre along it by this much, before the fit


def ridges(gray):
    """Mask of thin bright lines."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    return cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_TOPHAT, kernel) > MIN_RIDGE


def long_lines(mask, count=LINES):
    """The longest straight lines as a x + b y + c = 0 with a unit normal. Pieces of one line are joined."""
    w = mask.shape[1]
    found = cv2.HoughLinesP(
        mask.astype(np.uint8), 1, np.pi / 720, 90, minLineLength=w // 16, maxLineGap=w // 160
    )
    if found is None:
        return np.zeros((0, 3))
    seg = found.reshape(-1, 4).astype(float)
    seg = seg[np.argsort(-np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))]
    groups = []
    for s in seg:
        ends = s.reshape(2, 2)
        for g in groups:
            if np.abs(ends @ g["line"][:2] + g["line"][2]).max() < 8:
                g["points"].append(ends)
                break
        else:
            d = ends[1] - ends[0]
            n = np.array([-d[1], d[0]]) / np.hypot(*d)
            groups.append({"line": np.array([*n, -n @ ends[0]]), "points": [ends]})
    out = []
    for g in groups:
        p = np.concatenate(g["points"])
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        length = sum(np.hypot(*(e[1] - e[0])) for e in g["points"])
        out.append((length, [-vy, vx, vy * x0 - vx * y0]))
    out.sort(key=lambda v: -v[0])
    return np.array([line for _, line in out[:count]], float)


def _squares(a0, a1, b0, b1):
    """Homographies from the unit square: x = 0 and 1 on lines a0 and a1, y = 0 and 1 on b0 and b1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.stack([np.cross(a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))], 1)
        p = p[..., :2] / p[..., 2:]
        x, y = p[..., 0], p[..., 1]
        # Closed form for a square (Heckbert)
        dx1, dx2, dx3 = x[:, 1] - x[:, 2], x[:, 3] - x[:, 2], x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3]
        dy1, dy2, dy3 = y[:, 1] - y[:, 2], y[:, 3] - y[:, 2], y[:, 0] - y[:, 1] + y[:, 2] - y[:, 3]
        d = dx1 * dy2 - dx2 * dy1
        g, h = (dx3 * dy2 - dx2 * dy3) / d, (dx1 * dy3 - dx3 * dy1) / d
        H = np.stack(
            [
                np.stack([x[:, 1] - x[:, 0] + g * x[:, 1], x[:, 3] - x[:, 0] + h * x[:, 3], x[:, 0]], 1),
                np.stack([y[:, 1] - y[:, 0] + g * y[:, 1], y[:, 3] - y[:, 0] + h * y[:, 3], y[:, 0]], 1),
                np.stack([g, h, np.ones_like(g)], 1),
            ],
            1,
        )
    return H[np.isfinite(H).all((1, 2)) & (np.abs(p).max((1, 2)) < 1e5)]


def cameras(lines, size, court):
    """Each possible camera for two named pairs of lines: focal lengths, rotations, translations."""
    w, h = size
    n = len(lines)
    pick = np.array(
        [(*a, *b) for a in permutations(range(n), 2) for b in combinations(range(n), 2) if not {*a} & {*b}]
    )
    if not len(pick):
        return np.zeros(0), np.zeros((0, 3, 3)), np.zeros((0, 3))
    H = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]]) @ _squares(*lines[pick].transpose(1, 0, 2))
    # The two directions of the court are square to each other. That gives the focal length.
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = -(H[:, 0, 0] * H[:, 0, 1] + H[:, 1, 0] * H[:, 1, 1]) / (H[:, 2, 0] * H[:, 2, 1])
    ok = (f2 > (FOCAL[0] * w) ** 2) & (f2 < (FOCAL[1] * w) ** 2)
    H, f = H[ok], np.sqrt(f2[ok])
    M = H / np.stack([f, f, np.ones_like(f)], 1)[..., None]
    size1, size2 = np.linalg.norm(M[:, :, 0], axis=1), np.linalg.norm(M[:, :, 1], axis=1)
    out = []
    for x0, x1 in combinations(C.COURTS[court]["x"], 2):
        for y0, y1 in permutations(C.COURTS[court]["y"], 2):
            sx, sy = size1 / (x1 - x0), size2 / abs(y1 - y0)
            k = np.flatnonzero((sx / sy < RATIO) & (sy / sx < RATIO))
            s = np.sqrt(sx * sy)[k, None]
            r1, r2 = M[k, :, 0] / (x1 - x0) / s, M[k, :, 1] / (y1 - y0) / s
            t = M[k, :, 2] / s - r1 * x0 - r2 * y0
            side = np.where(t[:, 2:] < 0, -1, 1)  # the court is in front of the camera
            r1, r2, t = r1 * side, r2 * side, t * side
            U, _, V = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 2))
            R = U @ V
            height = -np.einsum("ni,ni->n", R[:, :, 2], t)
            good = (height > HEIGHT[0]) & (height < HEIGHT[1])
            out.append((f[k][good], R[good], t[good]))
    return tuple(np.concatenate(v) for v in zip(*out, strict=True))


def score(f, R, t, near, court, batch=2000):
    """Length of the court lines on bright lines, minus a part of the length that is not, for each camera."""
    h, w = near.shape
    names = C.X_NAMES + C.Y_NAMES
    ends = np.array([C.world_line(n, court) for n in names])
    points = (ends[:, :1] + np.linspace(0, 1, SAMPLES)[:, None] * (ends[:, 1:] - ends[:, :1])).reshape(-1, 3)
    out = []
    for i in range(0, len(f), batch):
        cam = points @ R[i : i + batch].transpose(0, 2, 1) + t[i : i + batch, None]
        ahead = cam[..., 2] > 0.3
        uv = cam[..., :2] / np.where(ahead, cam[..., 2], 1)[..., None] * f[i : i + batch, None, None]
        uv += np.array([w / 2, h / 2])
        seen = ahead & (uv >= 0).all(2) & (uv < [w, h]).all(2)
        px = np.where(seen[..., None], uv, 0).astype(int)
        on = near[px[..., 1], px[..., 0]] & seen
        split = (len(cam), len(names), SAMPLES)
        uv, seen, on = uv.reshape(*split, 2), seen.reshape(split), on.reshape(split)
        step = np.linalg.norm(np.diff(uv, axis=2), axis=3) * (seen[..., 1:] & seen[..., :-1])
        part = on.sum(2) / np.maximum(seen.sum(2), 1)
        out.append((step.sum(2) * (part - 0.3 * (1 - part)) * (part > 0.3)).sum(1))
    return np.concatenate(out) if out else np.zeros(0)


def _fit(gray, cam, court, half, far=True):
    """Measure the lines near their expected places and fit the camera to them.

    The far lines are thin, so they need a good camera first.
    """
    lines = C.measure_visible(gray, cam, court, half)
    near = {n: v for n, v in lines.items() if not n.endswith("far")}
    if not far and sum(n in near for n in C.Y_NAMES) >= 2:
        lines = near
    if sum(n in lines for n in C.X_NAMES) < 2 or sum(n in lines for n in C.Y_NAMES) < 2:
        return None
    return C.calibrate(lines, cam.size, court), lines


def find_camera(gray, court, tries=3):
    """Return (camera, measured lines, score) or None. The score is a length of lines in pixels."""
    h, w = gray.shape
    mask = ridges(gray)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f, R, t = cameras(long_lines(mask), (w, h), court)
    points = score(f, R, t, near, court)
    low = np.array([[x, y] for x in (0.2, 0.5, 0.8) for y in (0.8, 0.95)]) * [w, h]
    seen, best = [], None
    for k in np.argsort(-points)[:200]:
        if len(seen) == tries or points[k] <= 0:
            break
        cam = C.Camera(float(f[k]), cv2.Rodrigues(R[k])[0].ravel(), t[k], (w, h))
        floor = cam.pixel_to_floor(low)
        if any(np.abs(floor - other).max() < 0.5 for other in seen):
            continue  # almost the same camera as a better one
        seen.append(floor)
        fit = _fit(gray, cam, court, 14, far=False)
        if fit:
            c = fit[0]
            value = score(np.array([c.f]), c.R[None], c.tvec[None], near, court)[0]
            if best is None or value > best[2]:
                best = (*fit, float(value))
    if best is None:
        return None
    cam, lines, value = best
    for far in (False, True, True):
        cam, lines = _fit(gray, cam, court, 8, far) or (cam, lines)
    return cam, lines, value


def vote(found):
    """The reference of a clip: (key, camera, lines, votes) from {key: result of find_camera}.

    A hand-held camera turns but stays at its place. So the right cameras agree on the position and the
    focal length, and a wrong one is alone.
    """
    found = {k: v for k, v in found.items() if v is not None}
    best = None
    for cam, _, _ in found.values():
        group = {
            k: v
            for k, v in found.items()
            if np.linalg.norm(v[0].position - cam.position) < 0.5 and abs(v[0].f / cam.f - 1) < 0.05
        }
        rank = len(group), sum(v[2] for v in group.values())
        if best is None or rank > best[0]:
            best = rank, group
    if best is None:
        return None
    group = best[1]
    middle = np.median([v[0].f for v in group.values()])
    key = min(group, key=lambda k: abs(group[k][0].f - middle))
    return key, *group[key][:2], len(group)


def wall_rows(cam, court, height=2.2):
    """Rows of the picture above the heads of people at the far side line. Nothing moves there."""
    c = C.COURTS[court]
    x = np.linspace(-c["x"][-1], 3 * c["x"][-1], 50)
    p = np.stack([x, np.full(50, c["y"][-1]), np.full(50, height)], 1)
    uv = cam.project(p[p @ cam.R.T[:, 2] + cam.tvec[2] > 0.3])
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < cam.size[0])]
    return int(np.clip(uv[:, 1].min(), 0, cam.size[1]))
