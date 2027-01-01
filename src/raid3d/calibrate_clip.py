"""Find the court lines and calibrate every frame of the clip. Writes data/cameras.json."""

import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import court as C
from .clip import CLIP, ROOT, read_frames
from .find_court import find_camera, vote, wall_rows
from .motion import features, match, rotate_camera

LOOK = 7  # frames in which we look for the court without a hint
MIN_VOTES = 3  # frames that must find the same camera


def _init(ref_kp, ref_des, cam, court, rows):
    global _REF, _CAM, _COURT, _ROWS
    cv2.setNumThreads(1)
    _REF = ([cv2.KeyPoint(x, y, 1) for x, y in ref_kp], ref_des)
    _CAM, _COURT, _ROWS = cam, court, rows


def _one(gray):
    guess, inliers, _ = rotate_camera(_CAM, *match(_REF, features(gray, _ROWS)))
    cam, home = guess, _CAM.position
    for half in (14, 8):  # wide search first, because the first guess can be 10 px off
        lines = C.measure_visible(gray, cam, _COURT, half)
        cam = C.refine_pose(cam, lines, _COURT, home)
    return cam, inliers, lines


def _look(gray, court):
    cv2.setNumThreads(1)
    return find_camera(gray, court)


def find_reference(ex, grays):
    """The court, and the frame, camera and lines that the most frames agree with."""
    frames = np.linspace(0, len(grays) - 1, LOOK + 2).astype(int)[1:-1].tolist()
    jobs = [(court, f) for court in C.COURTS for f in frames]
    results = list(ex.map(_look, [grays[f] for _, f in jobs], [court for court, _ in jobs]))
    best = None
    for court in C.COURTS:
        found = {f: v for (c, f), v in zip(jobs, results, strict=True) if c == court}
        ref = vote(found)
        print(f"{court}: {ref[3] if ref else 0} of {LOOK} frames agree")
        if ref and (best is None or ref[3] > best[1][3]):
            best = court, ref
    if best is None or best[1][3] < MIN_VOTES:
        raise SystemExit("The court lines are not clear enough in this clip.")
    return best[0], *best[1][:3]


def main(workers=6):
    grays = read_frames(CLIP, gray=True)
    # One thread per worker. The workers read this when they load numpy.
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    # spawn, not fork: OpenCV threads deadlock in forked workers
    spawn = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn) as ex:
        court, ref, cam, lines = find_reference(ex, grays)
    res = C.line_residuals(cam, lines, court)
    rows = wall_rows(cam, court)
    kp, des = features(grays[ref], rows)
    with ProcessPoolExecutor(
        workers,
        mp_context=spawn,
        initializer=_init,
        initargs=([k.pt for k in kp], des, cam, court, rows),
    ) as ex:
        out = list(ex.map(_one, grays, chunksize=8))
    # Second pass: a hand moves slowly, so the camera position must be smooth over time.
    path = median_filter(np.array([o[0].position for o in out]), size=(31, 1), mode="nearest")
    cams = [C.refine_pose(c, ln, court, p, sigma_m=0.002) for (c, _, ln), p in zip(out, path, strict=True)]
    err = [
        float(np.median(np.abs(np.concatenate(list(C.line_residuals(c, o[2], court).values())))))
        for c, o in zip(cams, out, strict=True)
    ]
    data = {
        "court": court,
        "size": cam.size,
        "f": cam.f,
        "ref": ref,
        "line_rms_px": {k: round(float(np.sqrt((v**2).mean())), 2) for k, v in res.items()},
        "frames": [
            {"R": c.R.tolist(), "t": np.ravel(c.tvec).tolist(), "line_px": round(e, 3), "lines": len(o[2])}
            for c, e, o in zip(cams, err, out, strict=True)
        ],
    }
    (ROOT / "data/cameras.json").write_text(json.dumps(data))
    pos = np.array([c.position for c in cams])
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    print(
        f"{court}, reference frame {ref}, f={cam.f:.0f}, rows above the people {rows}, reference lines {data['line_rms_px']}"
    )
    print(
        f"{len(cams)} frames, line error median {np.median(err):.2f} px, max {max(err):.2f} (frame {np.argmax(err)})"
    )
    print(f"lines used min {min(len(o[2]) for o in out)}, max camera step {step.max() * 100:.1f} cm")


if __name__ == "__main__":
    sys.exit(main())
