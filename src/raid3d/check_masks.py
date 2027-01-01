"""Check that no two players share a mask, and draw the masks on some frames."""

import sys
from itertools import cycle

import cv2
import numpy as np

from .clip import CLIP, ROOT, read_frames
from .masks import load

COLORS = [(45, 185, 240), (60, 60, 220), (200, 80, 200), (80, 200, 80), (220, 160, 40), (140, 140, 140)]


def overlaps(masks, limit=0.25):
    """(frame, player, player, IoU) for each pair of masks that overlap too much."""
    out = []
    for i in range(masks.shape[1]):
        flat = masks[:, i].reshape(len(masks), -1).astype(np.float32)
        both = flat @ flat.T
        size = np.diag(both)
        for a in range(len(masks)):
            for b in range(a + 1, len(masks)):
                iou = both[a, b] / max(size[a] + size[b] - both[a, b], 1)
                if iou > limit:
                    out.append((i, a, b, float(iou)))
    return out


def jumps(masks, limit=60, min_pixels=400):
    """(frame, player, pixels) for each mask whose centre jumps between two frames."""
    out = []
    for p, player in enumerate(masks):
        before = None
        for i, m in enumerate(player):
            if m.sum() < min_pixels:
                before = None
                continue
            ys, xs = np.nonzero(m)
            now = np.array([xs.mean(), ys.mean()])
            if before is not None and np.linalg.norm(now - before) > limit:
                out.append((i, p, float(np.linalg.norm(now - before))))
            before = now
    return out


def draw(image, masks):
    out = image.copy()
    for m, c in zip(masks, cycle(COLORS)):
        out[m] = (0.45 * out[m] + 0.55 * np.array(c)).astype(np.uint8)
        edges, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, edges, -1, c, 2)
    return out


def main(path=ROOT / "data/masks.jpg", count=12):
    names, first, (x, y, w, h), masks = load()
    n = masks.shape[1]
    for i, a, b, iou in overlaps(masks):
        print(f"frame {first + i}: {names[a]} and {names[b]} share a mask, IoU {iou:.2f}")
    for i, p, d in jumps(masks):
        print(f"frame {first + i}: {names[p]} jumps {d:.0f} pixels")
    for p, name in enumerate(names):
        seen = masks[p].sum((1, 2)) >= 400
        print(f"{name}: seen in {seen.sum()} of {n} frames")
    pick = np.linspace(0, n - 1, count).astype(int)
    images = read_frames(CLIP, keep={first + i for i in pick})
    tiles = []
    for i in pick:
        t = draw(images[first + i][y : y + h, x : x + w], masks[:, i])
        cv2.putText(t, str(first + i), (12, 40), 0, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(t, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    rows = [np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows))
    print(path)


if __name__ == "__main__":
    main(*sys.argv[1:2])
