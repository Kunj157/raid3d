"""Find the players of a raid from person boxes. Writes data/players.json, the input of raid3d.masks.

The boxes come from any person detector (data/detections.npz: frame, box, score).
The court lines remove everybody who does not stand on the court, the boxes become tracks,
and the shirts and the walked distance tell who is the raider.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .check_masks import COLORS
from .clip import CLIP, ROOT, load_cameras, read_frames
from .court import COURTS
from .masks import shared_frames

START = 0.5  # score that starts a track
EDGE = 0.5  # metres. People near the lines stay, because they can cover a player
KEEP = 0.15  # score that continues a track
MAX_AGE = 15  # frames that a track waits for a hidden player
MIN_PART = 5  # boxes in a part of a track
MIN_LENGTH = 12  # boxes of a player. Shorter tracks are noise
MIN_CLEAR = 3  # clear views of a player. SAM 2 needs them to start
COLOR = 20.0  # shirt difference that counts like half of the overlap
WORST = 1.1  # a pair with a higher cost is not the same player
CLEAR = 0.15  # part of a box that a nearer person can cover in a clear view
JOIN_GAP = 20  # frames between two parts of the same track
RUN = 6.0  # m/s, faster than any player in a raid
INSIDE = 0.6  # part of the frames that a player stands on the court


def on_court(boxes, cam, court, margin=0.0):
    """True for each box whose lowest middle point is on the court."""
    x, y = COURTS[court]["x"], COURTS[court]["y"]
    feet = cam.pixel_to_floor(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    length = 2 * x[-1]  # both halves
    inside = (feet > [-margin, y[0] - margin]) & (feet < [length + margin, y[-1] + margin])
    return inside.all(1)


def iou(a, b):
    """IoU of each box in a with each box in b."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    both = np.clip(high - low, 0, None).prod(2)
    size = lambda v: (v[:, 2:4] - v[:, :2]).prod(1)  # noqa: E731
    return both / (size(a)[:, None] + size(b)[None] - both)


def covered(boxes):
    """Part of each box that the boxes of nearer persons cover. Nearer means lower feet."""
    out = np.zeros(len(boxes))
    for i, b in enumerate(boxes):
        for c in boxes:
            if c[3] > b[3]:
                w, h = np.minimum(b[2:4], c[2:4]) - np.maximum(b[:2], c[:2])
                out[i] = max(out[i], max(w, 0) * max(h, 0) / (b[2:4] - b[:2]).prod())
    return out


def shirt(image, box):
    """Median Lab colour of the middle of the upper body."""
    x0, y0, x1, y1 = box[:4]
    w, h = x1 - x0, y1 - y0
    part = image[int(y0 + 0.2 * h) : int(y0 + 0.45 * h) + 1, int(x0 + 0.3 * w) : int(x0 + 0.7 * w) + 1]
    lab = cv2.cvtColor(part, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    # Less brightness: a white number on the shirt changes it from view to view.
    return np.median(lab, 0) * [0.3, 1, 1]


def turned(boxes, before, now):
    """Move boxes from one frame to the next, as if only the camera turned."""
    mid = (boxes[:, :2] + boxes[:, 2:4]) / 2
    H = now.K @ now.R @ before.R.T @ np.linalg.inv(before.K)
    q = np.c_[mid, np.ones(len(mid))] @ H.T
    step = q[:, :2] / q[:, 2:] - mid
    return boxes + np.tile(step, 2)


def assign(tracks, now, color, some, least):
    """Best pairs (track, index of the box) between the tracks and some boxes of this frame."""
    if not tracks or not some:
        return []
    near = iou(np.array([t["box"] for t in tracks]), now[some])
    look = np.linalg.norm(np.array([t["color"] for t in tracks])[:, None] - color[some][None], axis=2) / COLOR
    cost = np.where(near < least, 9, 1 - near + 0.5 * np.minimum(look, 2))
    return [
        (tracks[i], some[j]) for i, j in zip(*linear_sum_assignment(cost), strict=True) if cost[i, j] < WORST
    ]


def link(boxes, colors, cams):
    """Join the boxes of all frames to tracks: a list of {frame: index of the box}.

    boxes[frame]: n x 5 with the score, colors[frame]: n x 3. Only people on the court.
    """
    tracks, before = [], None
    for f in sorted(boxes):
        now, color = boxes[f], colors[f]
        live = [t for t in tracks if f - t["last"] <= MAX_AGE]
        if live and before is not None:
            moved = turned(np.array([t["box"] for t in live]), cams[before], cams[f])
            for t, b in zip(live, moved, strict=True):
                t["box"] = b + np.tile(t["speed"], 2)
                t["speed"] = t["speed"] * 0.9
        free, open_tracks = set(range(len(now))), list(live)
        # Strong boxes first. A weak box of a half-hidden player must not take the track of another one.
        for strong in (True, False):
            some = [j for j in sorted(free) if (now[j, 4] >= START) == strong]
            for t, j in assign(open_tracks, now, color, some, 0.1 if strong else 0.4):
                age = f - t["last"]
                step = (now[j, :2] + now[j, 2:4] - t["box"][:2] - t["box"][2:]) / 2
                t["speed"] = t["speed"] + 0.3 * step / age
                t["box"], t["last"] = now[j, :4].copy(), f
                t["color"] = 0.9 * t["color"] + 0.1 * color[j]
                t["at"][f] = j
                free.discard(j)
                open_tracks = [o for o in open_tracks if o is not t]
        for j in sorted(free):
            held = [now[t["at"][f]] for t in live if f in t["at"]]
            double = len(held) and iou(now[j : j + 1], np.array(held)).max() > 0.7
            if now[j, 4] >= START and not double:
                tracks.append(
                    {
                        "box": now[j, :4].copy(),
                        "speed": np.zeros(2),
                        "last": f,
                        "color": color[j],
                        "at": {f: j},
                    }
                )
        before = f
    return [t["at"] for t in tracks if len(t["at"]) >= MIN_PART]


def feet(boxes, cam):
    return cam.pixel_to_floor(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def extend_back(tracks, boxes, colors, cams):
    """Follow each track backwards from its first frame, also with weak boxes."""
    used = {(f, j) for t in tracks for f, j in t.items()}
    for t in tracks:
        f = min(t)
        box, color, missed = boxes[f][t[f]][:4], colors[f][t[f]], 0
        while f - 1 in boxes and missed < MAX_AGE:
            f -= 1
            box = turned(box[None], cams[f + 1], cams[f])[0]
            some = [j for j in range(len(boxes[f])) if (f, j) not in used]
            pair = assign([{"box": box, "color": color}], boxes[f], colors[f], some, 0.4)
            missed = 0 if pair else missed + 1
            for _, j in pair:
                t[f], box = j, boxes[f][j][:4]
                used.add((f, j))
    return tracks


def join(tracks, boxes, colors, cams, fps):
    """Join parts of the same player: a short gap, a distance that they can run, and the same shirt."""
    tracks = sorted((dict(t) for t in tracks), key=min)
    while True:
        best = None
        for a in tracks:
            for b in tracks:
                end, start = max(a), min(b)
                if not 0 < start - end <= JOIN_GAP:
                    continue
                far = np.linalg.norm(
                    feet(boxes[end][[a[end]]], cams[end]) - feet(boxes[start][[b[start]]], cams[start])
                )
                look = np.linalg.norm(look_of(a, boxes, colors) - look_of(b, boxes, colors))
                if (
                    far < 0.5 + RUN * (start - end) / fps
                    and look < COLOR / 2
                    and (best is None or far < best[0])
                ):
                    best = far, a, b
        if best is None:
            return tracks
        best[1].update(best[2])
        tracks = [t for t in tracks if t is not best[2]]


def clear_frames(track, boxes):
    return [f for f in sorted(track) if covered(boxes[f])[track[f]] < CLEAR]


def look_of(track, boxes, colors):
    """Usual shirt colour, from the clear views if there are any."""
    return np.median([colors[f][track[f]] for f in clear_frames(track, boxes) or sorted(track)], 0)


def walked(track, boxes, cams, step=10):
    """Metres between the places of a player in clear views, every step frames."""
    at = {f: feet(boxes[f][[track[f]]], cams[f])[0] for f in clear_frames(track, boxes)}
    blocks = {}
    for f, xy in at.items():
        blocks.setdefault(f // step, []).append(xy)
    path = np.array([np.median(v, 0) for _, v in sorted(blocks.items())]).reshape(-1, 2)
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def choose(tracks, boxes, cams, court):
    """Split the tracks into players and people who stand at the edge of the court."""
    players, others = [], []
    for t in tracks:
        if len(t) < MIN_LENGTH or len(clear_frames(t, boxes)) < MIN_CLEAR:
            continue
        inside = np.mean([on_court(boxes[f][[j]], cams[f], court)[0] for f, j in t.items()])
        (players if inside >= INSIDE else others).append(t)
    return players, others


def find_raider(players, boxes, colors, cams):
    """Index of the raider: the other shirt and the longest way. Also returns both measures."""
    looks = np.array([look_of(t, boxes, colors) for t in players])
    other = [np.linalg.norm(looks[i] - np.median(np.delete(looks, i, 0), 0)) for i in range(len(looks))]
    way = [walked(t, boxes, cams) for t in players]
    return int(np.argmax(np.array(other) * np.array(way))), other, way


def start_boxes(tracks, boxes, every=30):
    """Boxes where SAM 2 starts, one {frame: box} for each track, only from clear views.

    Players share the start frames, because SAM 2 runs again for each other start. Each part of the
    track that has no such box gets its best one.
    """
    clear = [{f: boxes[f][t[f]] for f in clear_frames(t, boxes)} for t in tracks]
    score = [{f: b[4] for f, b in c.items()} for c in clear]
    out = [{} for _ in tracks]
    for f in shared_frames(score):
        for c, o in zip(clear, out, strict=True):
            if f in c:
                o[f] = c[f][:4]
    for c, o in zip(clear, out, strict=True):
        for part in sorted({f // every for f in c} - {f // every for f in o}):
            best = max((f for f in c if f // every == part), key=lambda f: c[f][4])
            o[best] = c[best][:4]
    return out


def crop_around(boxes, size, margin=0.08):
    """A 16:9 part of the picture (x, y, width, height) that holds all boxes."""
    low, high = boxes[:, :2].min(0), boxes[:, 2:4].max(0)
    w = max((high - low)[0], (high - low)[1] * 16 / 9) * (1 + 2 * margin)
    w = int(min(np.ceil(w / 16) * 16, size[0], size[1] * 16 // 9))
    h = w * 9 // 16
    x, y = np.clip((low + high) / 2 - [w / 2, h / 2], 0, [size[0] - w, size[1] - h]).astype(int)
    return [int(x), int(y), w, h]


def find(frames, detections, cams, court, fps=30.0):
    """The players file for these frames: {frame: picture} and {frame: n x 5 boxes with score}."""
    boxes, colors = {}, {}
    for f in sorted(frames):
        d = detections[f]
        d = d[d[:, 4] >= KEEP]
        boxes[f] = d[on_court(d, cams[f], court, EDGE)]
        colors[f] = np.array([shirt(frames[f], b) for b in boxes[f]]).reshape(-1, 3)
    tracks = extend_back(link(boxes, colors, cams), boxes, colors, cams)
    players, others = choose(join(tracks, boxes, colors, cams, fps), boxes, cams, court)
    if len(players) < 2:
        raise SystemExit("Found fewer than 2 players. Check the detections and the cameras.")
    raider, other, way = find_raider(players, boxes, colors, cams)
    for k in range(len(players)):
        print(f"track {k}: shirt difference {other[k]:.0f}, way {way[k]:.1f} m{', raider' * (k == raider)}")
    names = {raider: "raider"}
    for k in range(len(players)):
        names.setdefault(k, f"defender_{len(names)}")
    order = sorted(names, key=lambda k: k != raider)
    people = [(names[k], players[k]) for k in order]
    people += [(f"bystander_{k + 1}", t) for k, t in enumerate(others)]
    starts = start_boxes([t for _, t in people], boxes)
    crop = crop_around(
        np.array([boxes[f][j] for t in players for f, j in t.items()]), next(iter(cams.values())).size
    )
    low, high = np.array(crop[:2] * 2), np.array([crop[0] + crop[2], crop[1] + crop[3]] * 2)
    return {
        "first": min(frames),
        "last": max(frames),
        "crop": crop,
        "players": [
            {
                "name": name,
                "first": min(t),
                "last": max(t),
                "boxes": {
                    f: np.clip(b, low, high).round().astype(int).tolist() for f, b in sorted(start.items())
                },
            }
            for (name, t), start in zip(people, starts, strict=True)
        ],
    }


def draw(frames, spec, columns=4):
    """One picture for each start frame, with the names, to check the result by eye."""
    x, y, w, h = spec["crop"]
    tiles = []
    for f in sorted({f for p in spec["players"] for f in p["boxes"]}):
        im = frames[f].copy()
        for k, p in enumerate(spec["players"]):
            if f in p["boxes"]:
                x0, y0, x1, y1 = p["boxes"][f]
                c = COLORS[k % len(COLORS)]
                cv2.rectangle(im, (x0, y0), (x1, y1), c, 4)
                cv2.putText(im, p["name"], (x0, y0 - 10), 0, 1.0, c, 3)
        tile = cv2.resize(im[y : y + h, x : x + w], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(f), (10, 34), 0, 1.0, (255, 255, 255), 2)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("first", type=int, help="first frame of the raid")
    a.add_argument("last", type=int, help="last frame of the raid")
    a.add_argument("--detections", default=ROOT / "data/detections.npz")
    a.add_argument("--cameras", default=ROOT / "data/cameras.json")
    a.add_argument("--out", default=ROOT / "data/players.json")
    args = a.parse_args()
    d = np.load(args.detections)
    want = range(args.first, args.last + 1)
    court, cams = load_cameras(args.cameras)
    frames = read_frames(CLIP, keep=set(want))
    rows = np.c_[d["box"], d["score"]]
    spec = find(frames, {f: rows[d["frame"] == f] for f in want}, {f: cams[f] for f in want}, court)
    Path(args.out).write_text(json.dumps(spec, indent=1))
    picture = Path(args.out).with_suffix(".jpg")
    cv2.imwrite(str(picture), draw(frames, spec))
    print(f"{len(spec['players'])} people. Look at {picture} before you go on. You can correct {args.out}.")


if __name__ == "__main__":
    main()
