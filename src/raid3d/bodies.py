"""Make a 3D body for each player and frame with SAM 3D Body. Needs a GPU.

Each frame becomes one file in the output folder. When a Colab session stops,
start the step again: it continues with the first missing frame.
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .clip import CLIP, read_frames
from .masks import load

HF_REPO = "facebook/sam-3d-body-dinov3"
MIN_PIXELS = 400
MIN_PART = 0.4  # of the usual mask size of this player
KEEP = (
    "pred_vertices",
    "pred_cam_t",
    "pred_keypoints_3d",
    "pred_keypoints_2d",
    "shape_params",
    "mhr_model_params",
    "expr_params",
)


def boxes_from_masks(masks, margin=0.05):
    """Box (x0, y0, x1, y1) around each mask, with a small margin. Empty masks give NaN."""
    out = np.full((len(masks), 4), np.nan, np.float32)
    for i, m in enumerate(masks):
        if not m.any():
            continue
        ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        dx, dy = margin * (x1 - x0), margin * (y1 - y0)
        out[i] = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    return out


def clear_view(masks):
    """[player, frame]: True when enough of the player is visible to make a body.

    When another player covers most of a body, the model guesses a wrong pose. The scene step
    fills these short gaps from the frames before and after.
    """
    area = masks.sum((2, 3)).astype(float)
    usual = np.array([np.median(a[a > 0]) if a.any() else np.inf for a in area])
    return area >= np.maximum(MIN_PIXELS, MIN_PART * usual)[:, None]


def full_masks(masks, crop, size):
    x, y, w, h = crop
    out = np.zeros((len(masks), size[1], size[0]), np.uint8)
    out[:, y : y + h, x : x + w] = masks
    return out


def frame_file(folder, frame):
    return Path(folder) / f"{frame:05d}.npz"


def save_atomic(path, **data):
    """A stopped session must not leave half a file."""
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.savez_compressed(f, **data)
    part.replace(path)


def run(out, focal, frames=None, batch=0):
    import torch

    os.environ["MOMENTUM_ENABLED"] = "0"  # any value makes SAM 3D Body use its own MHR file
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    players, first, crop, masks = load()
    people = [i for i, p in enumerate(players) if not p.startswith("bystander")]
    clear = clear_view(masks)
    last = first + masks.shape[1] - 1
    if wrong := [f for f in frames or [] if not first <= f <= last]:
        raise SystemExit(
            f"Error: there are no masks for the frames {wrong}. Use frames from {first} to {last}"
        )
    todo = [f for f in (frames or range(first, first + masks.shape[1])) if not frame_file(out, f).exists()]
    if not todo:
        print("All frames are done")
        return
    images = read_frames(CLIP, keep=set(todo))
    estimator = SAM3DBodyEstimator(*load_sam_3d_body_hf(HF_REPO))
    np.save(out / "faces.npy", estimator.faces)
    begin = time.time()
    for k, f in enumerate(todo):
        im = cv2.cvtColor(images[f], cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        now = masks[:, f - first]
        seen = [i for i in people if clear[i, f - first]]
        big = full_masks(now[seen], crop, (w, h))
        boxes = boxes_from_masks(big)
        cam = torch.tensor([[[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]]], dtype=torch.float32)
        people_out = []
        step = batch or max(len(seen), 1)
        for a in range(0, len(seen), step):
            people_out += estimator.process_one_image(
                im, bboxes=boxes[a : a + step], masks=big[a : a + step], cam_int=cam, inference_type="body"
            )
        data = {n: np.stack([p[n] for p in people_out]).astype(np.float32) for n in KEEP} if seen else {}
        save_atomic(
            frame_file(out, f),
            players=np.array([players[i] for i in seen]),
            pixels=now[seen].sum((1, 2)),
            **data,
        )
        if k % 5 == 0 or k == len(todo) - 1:
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(
                f"frame {f}: {len(seen)} players, {(time.time() - begin) / (k + 1):.1f} s/frame, peak {peak:.1f} GB"
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out")
    a.add_argument("--focal", type=float, required=True, help="pixels, from data/cameras.json")
    a.add_argument("--frames", type=int, nargs="*", help="only these frames, for a short test")
    a.add_argument("--batch", type=int, default=0, help="players per batch, 0 = all players of the frame")
    args = a.parse_args()
    run(args.out, args.focal, args.frames, args.batch)
