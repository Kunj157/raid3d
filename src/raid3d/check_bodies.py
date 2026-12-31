"""Draw the outlines of the 3D bodies on the video and compare them with the masks."""

import sys

import cv2
import numpy as np

from .bodies import frame_file
from .check_masks import COLORS
from .clip import CLIP, load_cameras, read_frames
from .masks import load


def body_mask(cam_verts, faces, K, crop):
    """Which pixels of the crop the body covers. cam_verts are in camera coordinates."""
    x, y, w, h = crop
    uv = cam_verts @ K.T
    uv = uv[:, :2] / uv[:, 2:] - [x, y]
    out = np.zeros((h, w), np.uint8)
    for t in np.round(uv[faces]).astype(np.int32):
        cv2.fillConvexPoly(out, t, 1)
    return out.astype(bool)


def main(bodies, path, count=12):
    names, first, crop, masks = load()
    _, cams = load_cameras()
    faces = np.load(f"{bodies}/faces.npy")
    x, y, w, h = crop
    done = [i for i in range(masks.shape[1]) if frame_file(bodies, first + i).exists()]
    pick = sorted({done[k] for k in np.linspace(0, len(done) - 1, count).astype(int)})
    images = read_frames(CLIP, keep={first + i for i in pick})
    tiles, scores = [], {}
    for i in pick:
        tile = images[first + i][y : y + h, x : x + w].copy()
        d = np.load(frame_file(bodies, first + i))
        for j, name in enumerate(d["players"]):
            k = names.index(name)
            body = body_mask(d["pred_vertices"][j] + d["pred_cam_t"][j], faces, cams[first + i].K, crop)
            # How much of the mask the body covers. The mask misses hidden parts, so this is not an IoU.
            scores.setdefault(str(name), []).append((body & masks[k, i]).sum() / masks[k, i].sum())
            edges, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, edges, -1, COLORS[k], 2)
        tiles.append(cv2.resize(tile, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    for name, s in scores.items():
        print(f"{name}: the body covers {np.median(s):.0%} of the mask (median of {len(s)} frames)")
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)]))
    print(path)


if __name__ == "__main__":
    main(*sys.argv[1:3])
