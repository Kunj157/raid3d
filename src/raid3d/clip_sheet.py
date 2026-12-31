"""Make the picture sheet of the clip for the viewer. All faces are blurred.

The heads of the players come from the 3D bodies. Everybody else is in the background,
so everything above the floor that is not a player becomes blurred.
"""

import sys

import cv2
import numpy as np

from .bodies import frame_file
from .clip import CLIP, load_cameras, read_frames
from .court import COURTS
from .masks import load

SIZE = (480, 270)
COLUMNS = 8
HEAD_POINTS = slice(0, 5)  # nose, eyes, ears
HEAD_M = 0.17  # radius of the blurred circle


def hide_heads(image, heads):
    """heads: (x, y, radius) in pixels. Each circle becomes a few flat colours."""
    out = image.copy()
    for x, y, r in heads:
        x0, y0 = max(int(x - r), 0), max(int(y - r), 0)
        x1, y1 = min(int(x + r) + 1, image.shape[1]), min(int(y + r) + 1, image.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        part = image[y0:y1, x0:x1]
        flat = cv2.resize(cv2.resize(part, (3, 3), interpolation=cv2.INTER_AREA), (x1 - x0, y1 - y0))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        out[y0:y1, x0:x1][inside] = flat[inside]
    return out


def hide_background(image, floor_edge, players, sigma=9):
    """Blur everything above the far edge of the floor, but not the players."""
    soft = cv2.GaussianBlur(image, (0, 0), sigma)
    rows = np.arange(image.shape[0])[:, None]
    wall = rows < floor_edge[None, :]
    return np.where((wall & ~players)[..., None], soft, image)


def main(bodies, path):
    names, first, (x, y, w, h), masks = load()
    court, cams = load_cameras()
    n = masks.shape[1]
    images = read_frames(CLIP, keep=set(range(first, first + n)))
    rows = -(-n // COLUMNS)
    sheet = np.zeros((rows * SIZE[1], COLUMNS * SIZE[0], 3), np.uint8)
    far = COURTS[court]["y"][-1]
    for i in range(n):
        cam = cams[first + i]
        image = images[first + i][y : y + h, x : x + w]
        # 1 m in front of the far side line, so that feet and seated people on the red mat are hidden too.
        a, b = cam.project(np.array([[0, far - 1.0, 0], [6.0, far - 1.0, 0]])) - [x, y]
        edge = a[1] + (np.arange(w) - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
        d = np.load(frame_file(bodies, first + i))
        # A player without a body in this frame has no known head, so they are blurred like the background.
        sharp = [names.index(p) for p in d["players"]]
        player = cv2.dilate(masks[sharp, i].any(0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        image = hide_background(image, edge, player)
        heads = []
        for j in range(len(d["players"])):
            u, v = d["pred_keypoints_2d"][j][HEAD_POINTS].mean(0) - [x, y]
            depth = (d["pred_keypoints_3d"][j][HEAD_POINTS] + d["pred_cam_t"][j]).mean(0)[2]
            heads.append((u, v, HEAD_M * cam.f / depth))
        back = masks[names.index("bystander"), i]
        if back.any():
            ys, xs = np.nonzero(back)
            top = ys < ys.min() + 0.2 * np.ptp(ys)
            heads.append((xs[top].mean(), ys[top].mean(), 0.14 * np.ptp(ys)))
        small = cv2.resize(hide_heads(image, heads), SIZE, interpolation=cv2.INTER_AREA)
        r, c = divmod(i, COLUMNS)
        sheet[r * SIZE[1] : (r + 1) * SIZE[1], c * SIZE[0] : (c + 1) * SIZE[0]] = small
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_WEBP_QUALITY, 72])
    print(path)


if __name__ == "__main__":
    main(*sys.argv[1:3])
