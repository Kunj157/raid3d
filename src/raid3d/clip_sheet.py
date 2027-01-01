"""Make the picture sheet of the clip for the viewer. All faces are blurred.

The heads of the players come from the scene file, where wrong single frames are already removed.
Everybody else is in the background, so everything above the floor that is not a player becomes blurred.
"""

import sys

import cv2
import numpy as np

from .clip import CLIP, ROOT, load_cameras, read_frames
from .court import COURTS
from .masks import load
from .scene import read_scene

SIZE = (480, 270)
COLUMNS = 8
HEAD_M = 0.25  # length from the top of the head to the throat
MIN_PART = 0.6  # of the usual mask size. Below this, the place of the head is not sure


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


def head_vertices(positions, present):
    """The vertices that are almost always near the top of a body. All bodies have the same vertex order."""
    z = positions[present][..., 2]
    return (z.max(1, keepdims=True) - z < HEAD_M).mean(0) > 0.5


def clear_players(masks, present):
    """Which players are in the scene and not mostly hidden: [players, frames]."""
    size = masks.sum((2, 3)).astype(float)
    usual = np.array([np.median(s[s > 0]) for s in size])
    return present & (size >= MIN_PART * usual[:, None])


def main(scene, path, mask_file=ROOT / "data/masks.npz"):
    names, first, (x, y, w, h), masks = load(mask_file)
    meta, positions, _ = read_scene(scene)
    people = [names.index(p["name"]) for p in meta["players"]]
    present = np.array([p["present"] for p in meta["players"]], bool)
    head = head_vertices(positions, present)
    clear = clear_players(masks[people], present)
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
        # A player who is mostly hidden has no sure head, so they are blurred like the background.
        sharp = [people[k] for k in np.flatnonzero(clear[:, i])]
        player = cv2.dilate(masks[sharp, i].any(0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        image = hide_background(image, edge, player)
        heads = []
        for k in np.flatnonzero(present[:, i]):
            uv = cam.project(positions[k, i][head]) - [x, y]
            centre = (uv.min(0) + uv.max(0)) / 2
            heads.append((*centre, 1.15 * np.linalg.norm(uv - centre, axis=1).max()))
        for back in masks[[p for p, name in enumerate(names) if name.startswith("bystander")], i]:
            if not back.any():
                continue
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
