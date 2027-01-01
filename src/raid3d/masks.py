"""Follow each player through the demo window with SAM 2. Writes data/masks.npz.

SAM 2 is not a dependency of this package. Install it from
https://github.com/facebookresearch/sam2 and give the path of the weights.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from .clip import CLIP, ROOT, read_frames


def read_players(path):
    """The players file: first and last frame, crop (x, y, width, height) and the players.

    Each player has a name, the first and last frame in which they are really visible, and boxes in
    full-picture pixels (frame: x0, y0, x1, y1) where SAM 2 starts. Behind another person SAM 2 jumps
    to the wrong player, so masks outside the visible frames are removed.
    """
    d = json.loads(Path(path).read_text())
    for p in d["players"]:
        p["boxes"] = {int(f): box for f, box in p["boxes"].items()}
    return d


def keep_tracks(masks, players, first):
    """Remove the masks of each player outside their first and last frame."""
    out = masks.copy()
    for m, p in zip(out, players, strict=True):
        m[: max(p["first"] - first, 0)] = False
        m[p["last"] - first + 1 :] = False
    return out


def shared_frames(players):
    """A few frames in which each player is found at least once. players: {frame: score} for each."""
    left, out = [p for p in players if p], []
    while left:
        out.append(
            max(
                {f for p in left for f in p},
                key=lambda f: (sum(f in p for p in left), min(p[f] for p in left if f in p), -f),
            )
        )
        left = [p for p in left if out[-1] not in p]
    return out


def run(checkpoint, config, players_file, out, device):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    spec = read_players(players_file)
    people, first, (x, y, w, h) = spec["players"], spec["first"], spec["crop"]
    frames = read_frames(CLIP, keep=set(range(first, spec["last"] + 1)))
    masks = np.zeros((len(people), len(frames), h, (w + 7) // 8), np.uint8)  # 8 pixels in a byte
    predictor = build_sam2_video_predictor(config, checkpoint, device=device)

    # SAM 2 keeps its memory in half precision, but the weights are in full precision.
    def to_float(_, args, kwargs):
        def cast(v):
            return v.float() if torch.is_tensor(v) and v.is_floating_point() else v

        return tuple(map(cast, args)), {k: cast(v) for k, v in kwargs.items()}

    predictor.memory_attention.register_forward_pre_hook(to_float, with_kwargs=True)
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        for i, (_, im) in enumerate(sorted(frames.items())):
            crop = im[y : y + h, x : x + w]
            cv2.imwrite(f"{folder}/{i:05d}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 97])

        def follow(group, start, reverse):
            state = predictor.init_state(folder)
            for k in group:
                for frame, box in people[k]["boxes"].items():
                    b = np.array(box, np.float32) - [x, y, x, y]
                    predictor.add_new_points_or_box(state, frame - first, k, box=b)
            begin = time.time()
            steps = predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse)
            for i, ids, logits in steps:
                for obj, logit in zip(ids, logits, strict=True):
                    masks[obj, i] |= np.packbits((logit[0] > 0).cpu().numpy(), axis=-1)
                print(f"{'back' if reverse else 'forward'} {i} {time.time() - begin:.0f}s", flush=True)

        # Each player is followed from a frame with their box, forwards and backwards.
        groups, left = {}, set(range(len(people)))
        for frame in shared_frames([dict.fromkeys(p["boxes"], 1) for p in people]):
            groups[frame - first] = [k for k in sorted(left) if frame in people[k]["boxes"]]
            left -= set(groups[frame - first])
        for start, group in sorted(groups.items()):
            follow(group, start, False)
            if start > 0:
                follow(group, start, True)
    masks = keep_tracks(masks, people, first)
    save(out, [p["name"] for p in people], first, spec["crop"], masks)


def save(path, names, first, crop, packed):
    np.savez_compressed(path, masks=packed, players=names, first=first, crop=crop)
    pixels = np.bitwise_count(packed).sum((1, 2, 3), dtype=int).tolist()
    print("mask pixels", dict(zip(names, pixels, strict=True)))


def load_packed(path):
    """Like load, but the masks have 8 pixels in a byte."""
    d = np.load(path)
    return [str(p) for p in d["players"]], int(d["first"]), tuple(int(v) for v in d["crop"]), d["masks"]


def load(path: Path = ROOT / "data/masks.npz"):
    """Return (player names, first frame, crop, masks[player, frame, y, x])."""
    names, first, crop, packed = load_packed(path)
    return names, first, crop, np.unpackbits(packed, axis=-1, count=crop[2]).astype(bool)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint")
    a.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    a.add_argument(
        "--players", default=ROOT / "data/players.json", help="from raid3d.players, or demo/players.json"
    )
    a.add_argument("--out", default=ROOT / "data/masks.npz")
    a.add_argument("--device", default="cpu")
    args = a.parse_args()
    run(args.checkpoint, args.config, args.players, args.out, args.device)
