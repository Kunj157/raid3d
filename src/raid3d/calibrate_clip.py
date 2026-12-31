"""Calibrate every frame of the demo clip. Writes data/cameras.json."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import court as C
from .motion import features, match, rotate_camera

ROOT = Path(__file__).resolve().parents[2]
CLIP = ROOT / "data/clip/kabaddi-japan-2015-10-4.webm"
REF = 150  # frame with the hand-marked lines
COURT = "men_13x10"
WALL_ROWS = 580  # the gym wall above this row is static
# name: point, point, half search width (px), minimum contrast
SEGMENTS = {
    "end": ((130, 1015), (690, 830), 8, 25),
    "bonus": ((760, 970), (1000, 803), 8, 25),
    "baulk": ((1022, 978), (1100, 852), 8, 25),
    "mid": ((1610, 775), (1900, 890), 8, 25),
    "side_near": ((150, 1029), (680, 1052), 8, 25),
    "lobby_near": ((320, 962), (1900, 1024), 8, 25),
    "lobby_far": ((1330, 776.5), (1900, 784), 3, 5),
    "side_far": ((1340, 766.5), (1900, 773.5), 3, 5),
}


def read_frames(path, gray=False, keep=None):
    """Read the clip. keep: optional set of frame numbers to return as a dict."""
    cap = cv2.VideoCapture(str(path))
    out, i = {}, 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if keep is None or i in keep:
            out[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if gray else im
        i += 1
    return out if keep is not None else list(out.values())


def _init(ref_kp, ref_des, cam):
    global _REF, _CAM
    cv2.setNumThreads(1)
    _REF = ([cv2.KeyPoint(x, y, 1) for x, y in ref_kp], ref_des)
    _CAM = cam


def _one(gray):
    guess, inliers, _ = rotate_camera(_CAM, *match(_REF, features(gray, WALL_ROWS)))
    cam, home = guess, _CAM.position
    for half in (14, 8):  # wide search first, because the first guess can be 10 px off
        lines = C.measure_visible(gray, cam, COURT, half)
        cam = C.refine_pose(cam, lines, COURT, home)
    return cam, inliers, lines


def main(workers=6):
    grays = read_frames(CLIP, gray=True)
    g = grays[REF]
    lines = {k: C.measure_line(g, a, b, half=h, min_contrast=c) for k, (a, b, h, c) in SEGMENTS.items()}
    cam = C.calibrate(lines, (g.shape[1], g.shape[0]), COURT)
    res = C.line_residuals(cam, lines, COURT)
    kp, des = features(g, WALL_ROWS)
    # spawn, not fork: OpenCV threads deadlock in forked workers
    with ProcessPoolExecutor(
        workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init,
        initargs=([k.pt for k in kp], des, cam),
    ) as ex:
        out = list(ex.map(_one, grays, chunksize=8))
    # Second pass: a hand moves slowly, so the camera position must be smooth over time.
    path = median_filter(np.array([o[0].position for o in out]), size=(31, 1), mode="nearest")
    cams = [C.refine_pose(c, ln, COURT, p, sigma_m=0.002) for (c, _, ln), p in zip(out, path, strict=True)]
    err = [
        float(np.median(np.abs(np.concatenate(list(C.line_residuals(c, o[2], COURT).values())))))
        for c, o in zip(cams, out, strict=True)
    ]
    data = {
        "court": COURT,
        "size": cam.size,
        "f": cam.f,
        "ref": REF,
        "line_rms_px": {k: round(float(np.sqrt((v**2).mean())), 2) for k, v in res.items()},
        "frames": [
            {"R": c.R.tolist(), "t": np.ravel(c.tvec).tolist(), "line_px": round(e, 3), "lines": len(o[2])}
            for c, e, o in zip(cams, err, out, strict=True)
        ],
    }
    (ROOT / "data/cameras.json").write_text(json.dumps(data))
    pos = np.array([c.position for c in cams])
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    print(f"f={cam.f:.0f} reference lines {data['line_rms_px']}")
    print(
        f"{len(cams)} frames, line error median {np.median(err):.2f} px, max {max(err):.2f} (frame {np.argmax(err)})"
    )
    print(f"lines used min {min(len(o[2]) for o in out)}, max camera step {step.max() * 100:.1f} cm")


if __name__ == "__main__":
    sys.exit(main())
