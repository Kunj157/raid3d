"""The demo clip and how to read it."""

import json
from pathlib import Path

import cv2
import numpy as np

from .court import Camera

ROOT = Path(__file__).resolve().parents[2]
CLIP = ROOT / "data/clip/kabaddi-japan-2015-10-4.webm"


def read_frames(path, gray=False, keep=None):
    """Read the clip as a list, or only the frame numbers in keep as a dict."""
    cap = cv2.VideoCapture(str(path))
    out, i = {}, 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if keep is None or i in keep:
            out[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if gray else im
        i += 1
    if not out:
        raise FileNotFoundError(f"No frames in {path}. Run scripts/get_clip.py first.")
    return out if keep is not None else list(out.values())


def load_cameras(path=ROOT / "data/cameras.json"):
    """Return the court name and one camera for each frame of the clip."""
    d = json.loads(Path(path).read_text())
    cams = [
        Camera(d["f"], cv2.Rodrigues(np.array(c["R"]))[0].ravel(), np.array(c["t"]), tuple(d["size"]))
        for c in d["frames"]
    ]
    return d["court"], cams
