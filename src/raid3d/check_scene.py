"""Compare the finished scene with the player masks: do the bodies and their feet fit the video?

This measures the agreement with the picture, not the error in 3D.
"""

import sys

import cv2
import numpy as np

from .clip import ROOT, load_cameras
from .masks import load
from .scene import read_scene

CLEAR = 0.75  # of the usual mask size. Below this, the feet can be hidden


def foot_in_mask(mask, crop, cam):
    """The place on the floor of the lowest mask pixels."""
    ys, xs = np.nonzero(mask)
    low = ys >= ys.max() - 2
    return cam.pixel_to_floor([[xs[low].mean() + crop[0], ys.max() + crop[1]]])[0]


def covered(verts, faces, mask, crop, cam):
    """Part of the mask that the body covers."""
    uv = np.round(cam.project(verts) - crop[:2]).astype(np.int32)
    body = np.zeros(mask.shape, np.uint8)
    for t in uv[faces]:
        cv2.fillConvexPoly(body, t, 1)
    return (body.astype(bool) & mask).sum() / mask.sum()


def main(scene, mask_file=ROOT / "demo/masks.npz", camera_file=ROOT / "demo/cameras.json"):
    meta, positions, _ = read_scene(scene)
    names, first, crop, masks = load(mask_file)
    _, cams = load_cameras(camera_file)
    faces = np.reshape(meta["faces"], (-1, 3))
    for k, p in enumerate(meta["players"]):
        mask = masks[names.index(p["name"])]
        size = mask.sum((1, 2))
        frames = [f for f in np.flatnonzero(p["present"]) if size[f]]
        cover = [covered(positions[k, f], faces, mask[f], crop, cams[first + f]) for f in frames]
        feet = []
        for f in frames:
            if size[f] >= CLEAR * np.median(size[frames]):
                cam = cams[first + f]
                v = positions[k, f][cam.project(positions[k, f])[:, 1].argmax()]
                feet.append(np.linalg.norm(v[:2] - foot_in_mask(mask[f], crop, cam)))
        print(
            f"{p['name']}: the body covers {np.median(cover):.0%} of the mask ({len(frames)} frames), "
            f"lowest foot {np.median(feet):.2f} m from the mask ({len(feet)} frames), 9 of 10 below {np.percentile(feet, 90):.2f} m"
        )


if __name__ == "__main__":
    main(sys.argv[1])
