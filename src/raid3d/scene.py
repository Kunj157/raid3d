"""Put the 3D bodies on the court and write one small file for the web viewer.

Input: one file per frame from bodies.py, data/cameras.json and data/masks.npz.
World frame: see court.py. All values are metres.
"""

import argparse
import gzip
import json
from collections import deque
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from .bodies import frame_file
from .clip import ROOT, load_cameras
from .court import COURTS
from .masks import load

FPS = 30000 / 1001
MAX_GAP = 12  # frames that we fill between two seen frames
MAGIC = b"RAID3D02"
STEP = 0.001  # metres


def floor_factor(verts, cam):
    """Factor that moves a body along its view rays until its lowest point is on the floor.

    The picture of the body does not change. Points at or above the camera height
    never reach the floor and give NaN.
    """
    height = cam.position[2]
    drop = height - verts[:, 2].min()
    return height / drop if drop > 0.05 * height else np.nan


def fill_gaps(x, seen, max_gap=MAX_GAP):
    """Linear interpolation over short gaps. Returns the values and which frames are usable."""
    idx = np.flatnonzero(seen)
    usable = seen.copy()
    out = x.copy()
    for a, b in pairwise(idx):
        if 1 < b - a <= max_gap + 1:
            w = ((np.arange(a + 1, b) - a) / (b - a)).reshape(-1, *[1] * (x.ndim - 1))
            out[a + 1 : b] = (1 - w) * x[a] + w * x[b]
            usable[a + 1 : b] = True
    return out, usable


def runs(mask):
    """Start and end of each run of True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def smooth(x, window, order=2):
    n = len(x)
    if n < 5:
        return x
    w = min(window, n if n % 2 else n - 1)
    return savgol_filter(x, w, min(order, w - 1), axis=0)


def drop_jumps(shape, seen, limit=0.18):
    """Remove frames whose body form jumps away from both neighbours (mean metres per vertex)."""
    keep = seen.copy()
    idx = np.flatnonzero(seen)
    for a, b, c in zip(idx[:-2], idx[1:-1], idx[2:], strict=True):
        if c - a > 6:
            continue
        w = (b - a) / (c - a)
        middle = (1 - w) * shape[a] + w * shape[c]
        if np.linalg.norm(shape[b] - middle, axis=1).mean() > limit:
            keep[b] = False
    return keep


def place(cam_verts, seen, cams):
    """World positions of one player.

    cam_verts: [frames, vertices, 3] in camera coordinates.
    Returns the vertices, the usable frames, the body scale and the height over the floor.
    """
    n = len(cams)
    # A factor on the camera coordinates changes size and distance, but not the picture.
    factor = np.full(n, np.nan)
    for i in np.flatnonzero(seen):
        factor[i] = floor_factor(cams[i].cam_to_world(cam_verts[i]), cams[i])
    ok = np.isfinite(factor)
    if ok.sum() < 3:
        raise ValueError("too few frames with feet on the floor")
    # One player has one size. A foot in the air makes the factor too large, so use a low percentile.
    scale = float(np.percentile(factor[ok], 35))
    form = np.zeros_like(cam_verts)
    ray = np.zeros((n, 3))  # from the camera to the body centre, horizontal length 1
    dist = np.full(n, np.nan)  # horizontal distance of the body centre
    for i in np.flatnonzero(seen):
        eye = cams[i].position
        w = (cams[i].cam_to_world(cam_verts[i]) - eye) * scale
        centre = w.mean(0)
        form[i] = w - centre
        ray[i] = centre / np.linalg.norm(centre[:2])
        dist[i] = np.linalg.norm(centre[:2])
        # The camera is at chest height, so the ray to the body centre is almost flat and gives a
        # poor distance. The ray to the lowest point is steeper: move the body until it is on the floor.
        foot = w[w[:, 2].argmin()]
        if foot[2] < -0.05 * eye[2]:
            on_floor = centre + foot * (-eye[2] / foot[2] - 1)
            d = np.linalg.norm(on_floor[:2])
            if abs(d / dist[i] - 1) < 0.35:
                dist[i] = d

    keep = drop_jumps(form, seen)
    form, usable = fill_gaps(form, keep)
    ray, _ = fill_gaps(ray, keep)
    dist, _ = fill_gaps(dist, keep)
    out = np.zeros_like(form)
    lift = np.zeros(n)
    for a, b in runs(usable):
        # In a jump the feet look farther away, so a low percentile is nearer to the truth.
        d = percentile_filter(dist[a:b], 35, size=11, mode="nearest")
        d = uniform_filter1d(d, 7, mode="nearest")
        pos = np.array([c.position for c in cams[a:b]]) + ray[a:b] * d[:, None]
        out[a:b] = smooth(form[a:b], 7) + smooth(pos, 9)[:, None]
        # A gap of some centimetres is an error of the estimate, not a jump.
        z = out[a:b, :, 2].min(1)
        lift[a:b] = np.maximum(z - 0.06, 0)
        out[a:b, :, 2] += (lift[a:b] - z)[:, None]
    return out, usable, scale, lift


def vertex_seen(verts, cam, mask, crop, grow=5):
    """True for each vertex whose place in the picture is inside the mask of the player."""
    x, y, w, h = crop
    big = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8))
    uv = np.round(cam.project(verts)).astype(int) - [x, y]
    ok = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
    out = np.zeros(len(verts), bool)
    out[ok] = big[uv[ok, 1], uv[ok, 0]] > 0
    return out


def simplify(template, faces, target):
    """Pick about `target` original vertices and new faces between them."""
    import fast_simplification

    if len(template) <= target:
        return np.arange(len(template)), faces
    pts, tri = fast_simplification.simplify(
        template.astype(np.float32), faces.astype(np.int32), target_reduction=1 - target / len(template)
    )
    near = cKDTree(template).query(pts)[1]
    pick, inv = np.unique(near, return_inverse=True)
    tri = inv[tri]
    good = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    return pick, tri[good]


def free_space(raider, defenders, court, cell=0.1):
    """Floor area (m2) of the half court that is nearer to the raider than to any defender."""
    c = COURTS[court]
    xs = np.arange(cell / 2, c["x"][-1], cell)
    ys = np.arange(cell / 2, c["y"][-1], cell)
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    d = np.linalg.norm(grid - raider, axis=1)
    for p in defenders:
        grid, d = (v[keep] for keep in [d < np.linalg.norm(grid - p, axis=1)] for v in (grid, d))
    return len(grid) * cell**2


def chain_of_neighbours(faces, count):
    """An order of the vertices where each one comes after a neighbour, and the place of that neighbour."""
    near = [set() for _ in range(count)]
    for a, b, c in np.reshape(faces, (-1, 3)):
        near[a] |= {b, c}
        near[b] |= {a, c}
        near[c] |= {a, b}
    order, parent, place = [], [], {}
    for start in range(count):
        if start in place:
            continue
        place[start] = len(order)
        parent.append(max(len(order) - 1, 0))
        order.append(start)
        queue = deque([start])
        while queue:
            v = queue.popleft()
            for n in sorted(near[v]):
                if n not in place:
                    place[n] = len(order)
                    parent.append(place[v])
                    order.append(n)
                    queue.append(n)
    return np.array(order), np.array(parent, np.uint16)


def write_scene(path, meta, positions, seen):
    """Write the scene file. Layout after unzip, little endian:

    magic, uint32 length of the header, header (JSON), uint16 parent of each vertex,
    low bytes of all steps, high bytes of all steps, visible flags (uint8).

    Positions are in STEP metres. A step is the movement since the frame before, minus the same
    movement of the parent vertex. Neighbours move almost together, so most steps are near zero.
    Sums wrap in 16 bits. Negative steps are stored as odd numbers (zigzag).
    """
    q = np.round(positions / STEP)
    if np.abs(q).max() > 32767:
        raise ValueError("a vertex is more than 32 m away from the court corner")
    order, parent = chain_of_neighbours(meta["faces"], meta["vertices"])
    place = np.argsort(order)
    meta = {**meta, "faces": place[np.array(meta["faces"], int)].tolist()}
    q = q[:, :, order].astype(np.int16)
    move = np.diff(q, axis=1, prepend=np.zeros_like(q[:, :1]))
    step = move.copy()
    step[:, :, 1:] -= move[:, :, parent[1:]]
    zigzag = ((step << 1) ^ (step >> 15)).astype("<u2")
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    raw = MAGIC + np.uint32(len(head)).tobytes() + head + parent.astype("<u2").tobytes()
    raw += (zigzag & 255).astype(np.uint8).tobytes() + (zigzag >> 8).astype(np.uint8).tobytes()
    raw += seen[:, :, order].astype(np.uint8).tobytes()
    Path(path).write_bytes(gzip.compress(raw, 9, mtime=0))


def read_scene(path):
    """Header, positions in metres and visible flags. The vertices are in the order of the file."""
    raw = gzip.decompress(Path(path).read_bytes())
    if raw[:8] != MAGIC:
        raise ValueError(f"{path} is not a scene file of this version")
    n = int(np.frombuffer(raw, "<u4", 1, 8)[0])
    meta = json.loads(raw[12 : 12 + n])
    shape = (len(meta["players"]), meta["frames"], meta["vertices"])
    count, at = int(np.prod(shape)) * 3, 12 + n
    parent = np.frombuffer(raw, "<u2", shape[2], at)
    at += shape[2] * 2
    low, high = (np.frombuffer(raw, np.uint8, count, at + i * count).astype(np.uint16) for i in (0, 1))
    zigzag = low | high << 8
    move = ((zigzag >> 1) ^ -(zigzag & 1)).astype(np.int16).reshape(*shape, 3)
    for v in range(1, shape[2]):
        move[:, :, v] += move[:, :, parent[v]]
    seen = np.frombuffer(raw, np.uint8, offset=at + 2 * count).reshape(shape)
    return meta, np.cumsum(move, axis=1, dtype=np.int16) * STEP, seen


def build(bodies, out, target=3000, mask_file=ROOT / "data/masks.npz"):
    bodies = Path(bodies)
    court, all_cams = load_cameras()
    names, first, crop, masks = load(mask_file)
    n = masks.shape[1]
    cams = all_cams[first : first + n]
    faces = np.load(bodies / "faces.npy")
    people = [p for p in names if p != "bystander"]
    data = [np.load(frame_file(bodies, first + i)) for i in range(n)]
    n_vert = next(d["pred_vertices"].shape[1] for d in data if len(d["players"]))
    template = next(d["pred_vertices"][0] for d in data if len(d["players"]))
    pick, tri = simplify(template, faces, target)

    positions = np.zeros((len(people), n, len(pick), 3))
    seen = np.zeros((len(people), n, len(pick)), np.uint8)
    usable = np.zeros((len(people), n), bool)
    info = []
    for k, name in enumerate(people):
        cam_verts, has = np.zeros((n, n_vert, 3)), np.zeros(n, bool)
        for i, d in enumerate(data):
            j = np.flatnonzero(d["players"] == name)
            if len(j):
                cam_verts[i] = d["pred_vertices"][j[0]] + d["pred_cam_t"][j[0]]
                has[i] = True
        world, usable[k], scale, lift = place(cam_verts, has, cams)
        positions[k] = world[:, pick]
        m = masks[names.index(name)]
        raw_seen = np.array([vertex_seen(positions[k, i], cams[i], m[i], crop) for i in range(n)], float)
        seen[k] = np.round(uniform_filter1d(raw_seen, 5, axis=0, mode="nearest") * 255)
        seen[k][~usable[k]] = 0
        info.append(
            {
                "name": name,
                "role": "raider" if name == "raider" else "defender",
                "scale": round(scale, 3),
                "present": usable[k].astype(int).tolist(),
                "visible": [round(float(v), 2) for v in raw_seen.mean(1)],
                "lift": [round(float(v), 3) for v in lift],
            }
        )
        print(
            f"{name}: {has.sum()} of {n} frames, scale {scale:.3f}, visible {raw_seen[usable[k]].mean():.0%}"
        )

    r = people.index("raider")
    others = [k for k in range(len(people)) if k != r]
    ground = positions[..., :2].mean(2)
    area, gap, who, where = [], [], [], []
    for i in range(n):
        near = [k for k in others if usable[k, i]] if usable[r, i] else []
        area.append(round(free_space(ground[r, i], [ground[k, i] for k in near], court), 2) if near else None)
        best = (None, None, None)
        if near:
            tree = cKDTree(positions[r, i])
            for k in near:
                d, j = tree.query(positions[k, i])
                if best[0] is None or d.min() < best[0]:
                    best = (
                        float(d.min()),
                        k,
                        (positions[r, i][j[d.argmin()]], positions[k, i][d.argmin()]),
                    )
        gap.append(None if best[0] is None else round(best[0], 3))
        who.append(best[1])
        where.append(None if best[2] is None else [p.round(3).tolist() for p in best[2]])
    meta = {
        "court": {"name": court, **{k: list(v) for k, v in COURTS[court].items()}},
        "fps": FPS,
        "first": first,
        "frames": n,
        "vertices": len(pick),
        "faces": tri.ravel().tolist(),
        "players": info,
        "freeSpace": area,
        "gap": gap,
        "gapPlayer": who,
        "gapEnds": where,
        "camera": [
            {"p": c.position.round(4).tolist(), "R": c.R.round(5).ravel().tolist(), "f": round(c.f, 1)}
            for c in cams
        ],
        "videoSize": list(cams[0].size),
    }
    write_scene(out, meta, positions, seen)
    print(f"{out}: {Path(out).stat().st_size / 1e6:.1f} MB, {len(pick)} vertices per player")
    return meta


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("bodies")
    a.add_argument("out")
    a.add_argument("--vertices", type=int, default=3000)
    args = a.parse_args()
    build(args.bodies, args.out, args.vertices)
