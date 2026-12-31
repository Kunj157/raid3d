"""Follow each player through the demo window with SAM 2. Writes data/masks.npz.

SAM 2 is not a dependency of this package. Install it from
https://github.com/facebookresearch/sam2 and give the path of the weights.
"""

import argparse
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .clip import CLIP, ROOT, read_frames

FIRST, LAST = 120, 204
# SAM 2 works at 1024 x 1024, so a crop around the raid gives finer masks.
X0, Y0, W, H = 640, 420, 960, 540
PLAYERS = ("raider", "defender_7", "defender_53", "defender_left", "defender_catcher", "bystander")
# When each player is really visible. Behind the man in black, SAM 2 jumps to another player,
# so masks outside these frames are removed.
TRACKS = {
    "raider": (120, 204),
    "defender_7": (120, 157),
    "defender_53": (120, 161),
    "defender_left": (120, 191),
    "defender_catcher": (155, 204),
    "bystander": (120, 204),
}
# Boxes in full-picture pixels, drawn by hand: frame -> player -> x0, y0, x1, y1
BOXES = {
    120: {
        "raider": (1085, 612, 1220, 814),
        "defender_7": (1132, 620, 1278, 872),
        "defender_53": (1262, 663, 1444, 875),
        "defender_left": (853, 632, 994, 822),
        "bystander": (685, 480, 862, 958),
    },
    150: {
        "raider": (1165, 580, 1292, 830),
        "defender_7": (872, 568, 1042, 864),
        "defender_53": (1045, 606, 1200, 872),
    },
    180: {
        "raider": (1022, 576, 1182, 848),
        "defender_left": (985, 606, 1106, 794),
        "defender_catcher": (1158, 612, 1282, 794),
        "bystander": (680, 440, 908, 958),
    },
    195: {
        "raider": (1016, 578, 1172, 800),
        "defender_catcher": (1118, 586, 1298, 796),
    },
}


def keep_tracks(masks, first=FIRST):
    """Remove the masks of a player outside the frames in TRACKS."""
    out = masks.copy()
    for p, name in enumerate(PLAYERS):
        start, end = TRACKS[name]
        out[p, : start - first] = False
        out[p, end - first + 1 :] = False
    return out


def run(checkpoint, config, last, device):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    frames = read_frames(CLIP, keep=set(range(FIRST, last + 1)))
    n = len(frames)
    masks = np.zeros((len(PLAYERS), n, H, W), bool)
    predictor = build_sam2_video_predictor(config, checkpoint, device=device)

    # SAM 2 keeps its memory in half precision, but the weights are in full precision.
    def to_float(_, args, kwargs):
        def cast(v):
            return v.float() if torch.is_tensor(v) and v.is_floating_point() else v

        return tuple(map(cast, args)), {k: cast(v) for k, v in kwargs.items()}

    predictor.memory_attention.register_forward_pre_hook(to_float, with_kwargs=True)
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        for i, (_, im) in enumerate(sorted(frames.items())):
            crop = im[Y0 : Y0 + H, X0 : X0 + W]
            cv2.imwrite(f"{folder}/{i:05d}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 97])

        def follow(players, start, reverse):
            state = predictor.init_state(folder)
            for frame, boxes in BOXES.items():
                for name in players & boxes.keys():
                    if frame <= last:
                        b = np.array(boxes[name], np.float32) - [X0, Y0, X0, Y0]
                        predictor.add_new_points_or_box(state, frame - FIRST, PLAYERS.index(name), box=b)
            begin = time.time()
            steps = predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse)
            for i, ids, logits in steps:
                for obj, logit in zip(ids, logits, strict=True):
                    masks[obj, i] |= (logit[0] > 0).cpu().numpy()
                print(f"{'back' if reverse else 'forward'} {i} {time.time() - begin:.0f}s", flush=True)

        # A player who is first marked later is followed from there, forwards and backwards.
        first_box = {}
        for frame in sorted(f for f in BOXES if f <= last):
            for name in BOXES[frame]:
                first_box.setdefault(name, frame - FIRST)
        for start in sorted(set(first_box.values())):
            group = {name for name, frame in first_box.items() if frame == start}
            follow(group, start, False)
            if start > 0:
                follow(group, start, True)
    masks = keep_tracks(masks)
    np.savez_compressed(
        ROOT / "data/masks.npz",
        masks=np.packbits(masks, axis=-1),
        players=PLAYERS,
        first=FIRST,
        crop=(X0, Y0, W, H),
    )
    print("mask pixels per player", dict(zip(PLAYERS, masks.sum((1, 2, 3)).tolist(), strict=True)))


def load(path: Path = ROOT / "data/masks.npz"):
    """Return (player names, first frame, crop, masks[player, frame, y, x])."""
    d = np.load(path)
    crop = tuple(int(v) for v in d["crop"])
    masks = np.unpackbits(d["masks"], axis=-1, count=crop[2]).astype(bool)
    return [str(p) for p in d["players"]], int(d["first"]), crop, masks


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint")
    a.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    a.add_argument("--last", type=int, default=LAST)
    a.add_argument("--device", default="cpu")
    args = a.parse_args()
    run(args.checkpoint, args.config, args.last, args.device)
