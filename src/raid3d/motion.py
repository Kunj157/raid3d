"""Camera rotation per frame from the static background.

A rotation is only the first guess: the phone stabiliser also shifts the picture.
The final pose of each frame comes from the painted lines (court.refine_pose).
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .court import Camera


def features(gray, rows, n=2000):
    """SIFT on the top rows (gym wall) at half size. Only a first guess needs it."""
    small = cv2.resize(gray[:rows], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    kp, des = cv2.SIFT_create(nfeatures=n).detectAndCompute(small, None)
    return [cv2.KeyPoint(k.pt[0] * 2, k.pt[1] * 2, 1) for k in kp], des


def match(ref, cur, ratio=0.75):
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ref[1], cur[1], k=2)
    good = [a for a, b in m if a.distance < ratio * b.distance]
    p = np.float32([ref[0][a.queryIdx].pt for a in good])
    q = np.float32([cur[0][a.trainIdx].pt for a in good])
    return p, q


def rotate_camera(cam_ref, p_ref, p_cur):
    """Return (camera for the current frame, inlier count, rms pixels)."""
    if len(p_ref) < 20:
        raise ValueError("too few background matches")
    _, inl = cv2.findHomography(p_ref, p_cur, cv2.USAC_MAGSAC, 2.0)
    inl = inl.ravel().astype(bool)
    p, q = p_ref[inl].astype(float), p_cur[inl].astype(float)
    K = cam_ref.K
    rays = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T

    def res(w):
        r = rays @ cv2.Rodrigues(w)[0].T @ K.T
        return (r[:, :2] / r[:, 2:] - q).ravel()

    s = least_squares(res, np.zeros(3), loss="soft_l1")
    dR = cv2.Rodrigues(s.x)[0]
    cam = Camera(cam_ref.f, cv2.Rodrigues(dR @ cam_ref.R)[0].ravel(), dR @ cam_ref.tvec, cam_ref.size)
    rms = float(np.sqrt((res(s.x).reshape(-1, 2) ** 2).sum(1).mean()))
    return cam, int(inl.sum()), rms
