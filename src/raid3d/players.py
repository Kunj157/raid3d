"""Find the players of a raid from person boxes, and the masks of each player.

The boxes come from any person detector (data/detections.npz: frame, box, score).

1. python -m raid3d.players start --frames FIRST LAST
   The court lines remove everybody who does not stand on the court. The boxes become short, sure
   pieces of tracks. Writes data/pieces.json.
2. python -m raid3d.masks CHECKPOINT --players data/pieces.json --out data/pieces.npz
   SAM 2 follows each piece forwards and backwards.
3. python -m raid3d.players finish
   Two pieces are the same player if SAM 2 reaches each one from the other. The shirts and the walked
   distance tell who is the raider. Writes data/players.json, data/players.jpg and data/masks.npz.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .check_masks import COLORS
from .clip import CLIP, ROOT, load_cameras, read_frames
from .court import COURTS
from .masks import keep_tracks, load_packed, read_players, save, shared_frames

EDGE = 0.5  # metres. People near the lines stay, because they can cover a player
KEEP = 0.25  # lowest score of a box
DOUBLE = 0.65  # two boxes that overlap more than this show the same person
SURE, MARGIN = 0.5, 0.2  # overlap of a sure pair of boxes, and how much better it is than the next one
MIN_PART = 5  # boxes in a piece of a track
MIN_LENGTH = 12  # boxes of a player. Shorter tracks are noise
MIN_CLEAR = 3  # clear views of a player. SAM 2 needs them to start
COLOR = 15.0  # shirts with a larger difference are not the same
ALONE = 0.35  # part of a start box that another person can share
JUMP = 0.15  # lowest overlap of the masks of one person in two frames
AGREE = 0.5  # overlap of two masks of the same person
CLEAR = 0.15  # part of a box that a nearer person can cover in a clear view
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


def crowded(boxes):
    """How much each box shares with another person: the common part of the smaller one of two boxes."""
    low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:4], boxes[None, :, 2:4])
    size = (boxes[:, 2:4] - boxes[:, :2]).prod(1)
    part = np.clip(high - low, 0, None).prod(2) / np.minimum(size[:, None], size[None])
    np.fill_diagonal(part, 0)
    return part.max(1, initial=0)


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


def no_doubles(boxes):
    """Keep only the best of several boxes around the same person."""
    order = np.argsort(-boxes[:, 4])
    keep = []
    for i in order:
        if not keep or iou(boxes[[i]], boxes[keep]).max() < DOUBLE:
            keep.append(i)
    return boxes[sorted(keep)]


def pieces(boxes, colors, cams):
    """Short, sure parts of tracks: a list of {frame: index of the box}.

    Two boxes belong together only if each is clearly the best partner of the other one. When people
    cross, the piece ends, and join() finds the right continuation with more knowledge.
    """
    done, live = [], []
    for f in sorted(boxes):
        now = boxes[f]
        done += [t for t in live if f - max(t) > 2]
        live = [t for t in live if f - max(t) <= 2]
        free = set(range(len(now)))
        if live and len(now):
            last = [turned(boxes[max(t)][[t[max(t)]], :4], cams[max(t)], cams[f])[0] for t in live]
            near = iou(np.array(last), now)
            look = np.array([colors[max(t)][t[max(t)]] for t in live])
            near[np.linalg.norm(look[:, None] - colors[f][None], axis=2) > COLOR] = 0
            for i, t in enumerate(live):
                j = int(np.argmax(near[i]))
                rest = max(np.delete(near[i], j).max(initial=0), np.delete(near[:, j], i).max(initial=0))
                if near[i, j] > SURE and near[i, j] - rest > MARGIN:
                    t[f] = j
                    free.discard(j)
        live += [{f: j} for j in sorted(free)]
    return [t for t in done + live if len(t) >= MIN_PART]


def feet(boxes, cam):
    return cam.pixel_to_floor(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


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


def crop_around(boxes, size, margin=0.08):
    """A 16:9 part of the picture (x, y, width, height) that holds all boxes."""
    low, high = boxes[:, :2].min(0), boxes[:, 2:4].max(0)
    w = max((high - low)[0], (high - low)[1] * 16 / 9) * (1 + 2 * margin)
    w = int(min(np.ceil(w / 16) * 16, size[0], size[1] * 16 // 9))
    h = w * 9 // 16
    x, y = np.clip((low + high) / 2 - [w / 2, h / 2], 0, [size[0] - w, size[1] - h]).astype(int)
    return [int(x), int(y), w, h]


def read(frames, detections, cams, court):
    """The boxes of people on the court and their shirt colours, for each frame."""
    boxes, colors = {}, {}
    for f in sorted(frames):
        d = detections[f]
        d = d[d[:, 4] >= KEEP]
        boxes[f] = no_doubles(d[on_court(d, cams[f], court, EDGE)])
        colors[f] = np.array([shirt(frames[f], b) for b in boxes[f]]).reshape(-1, 3)
    return boxes, colors


def start(boxes, colors, cams, court):
    """One start box for each sure piece of a track, in the format of raid3d.masks."""
    # A box with two people starts a mask of two people, so a piece needs a view with one person.
    alone = {f: crowded(b) < ALONE for f, b in boxes.items()}
    found = pieces(boxes, colors, cams)
    score = [{f: boxes[f][j][4] for f, j in t.items() if alone[f][j]} for t in found]
    parts = [t for t, views in zip(found, score, strict=True) if len(views) >= MIN_CLEAR]
    score = [views for views in score if len(views) >= MIN_CLEAR]
    shared = shared_frames(score)
    on = [b for t in parts for f, j in t.items() if on_court(b := boxes[f][[j]], cams[f], court)[0]]
    if not on:
        raise SystemExit("Found no players. Check the detections and the cameras.")
    crop = crop_around(np.concatenate(on), next(iter(cams.values())).size)
    low, high = np.array(crop[:2] * 2), np.array([crop[0] + crop[2], crop[1] + crop[3]] * 2)
    first, last = min(boxes), max(boxes)
    people = []
    for k, t in enumerate(parts):
        f = next(f for f in shared if f in score[k])
        box = np.clip(boxes[f][t[f]][:4], low, high).round().astype(int).tolist()
        people.append({"name": f"piece_{k + 1}", "first": first, "last": last, "boxes": {f: box}})
    return {"first": first, "last": last, "crop": crop, "players": people}


def overlap(a, b):
    """IoU of two masks with 8 pixels in a byte."""
    both, either = np.bitwise_count(a & b).sum(dtype=int), np.bitwise_count(a | b).sum(dtype=int)
    return both / either if either else 0.0


def holds_two(masks, step=3, least=3):
    """True for each start whose mask holds two other people who do not touch each other."""
    n = len(masks)
    small = masks[:, ::step, ::2]  # enough rows and frames for this question
    area = np.bitwise_count(small).sum((2, 3), dtype=int)
    part = np.zeros((n, n, small.shape[1]))  # part of b that lies in a
    for a, b in combinations(range(n), 2):
        both = np.bitwise_count(small[a] & small[b]).sum((1, 2), dtype=int)
        part[a, b], part[b, a] = both / np.maximum(area[b], 1), both / np.maximum(area[a], 1)
    out = []
    for a in range(n):
        frames = np.zeros(small.shape[1], bool)
        for b, c in combinations([k for k in range(n) if k != a], 2):
            apart = np.maximum(part[b, c], part[c, b]) < 0.2
            frames |= (part[a, b] > 0.7) & (part[a, c] > 0.7) & apart
        out.append(frames.sum() >= least)
    return np.array(out)


def same_player(a, b, seeds, masks):
    """How sure it is that two starts show the same player: each one must reach the other."""
    fa, fb = seeds[a], seeds[b]
    if fa == fb:
        return overlap(masks[a, fa], masks[b, fb])
    return min(overlap(masks[a, fb], masks[b, fb]), overlap(masks[b, fa], masks[a, fa]))


def group(seeds, masks):
    """Join the starts that show the same player. Two different people in one frame never join."""
    n = len(seeds)
    sure = {(a, b): same_player(a, b, seeds, masks) for a, b in combinations(range(n), 2)}
    groups = [[k] for k in range(n)]
    for a, b in sorted(sure, key=sure.get, reverse=True):
        if sure[a, b] < AGREE:
            break
        x, y = (next(g for g in groups if k in g) for k in (a, b))
        if x is y:
            continue
        if any(seeds[i] == seeds[j] and sure[min(i, j), max(i, j)] < AGREE for i in x for j in y):
            continue
        groups.remove(y)
        x += y
    return groups


def combine(members, seeds, masks):
    """The mask of one player in each frame, and the distance in frames to the nearest start.

    Between two starts, both must agree. If they do not, the player is hidden there.
    """
    members = sorted(members, key=lambda k: seeds[k])
    out = np.zeros_like(masks[0])
    far = np.zeros(len(out), int)
    for f in range(len(out)):
        left = [k for k in members if seeds[k] <= f][-1:]
        right = [k for k in members if seeds[k] >= f][:1]
        near = min(left + right, key=lambda k: abs(seeds[k] - f))
        far[f] = abs(seeds[near] - f)
        if not left or not right or overlap(masks[left[0], f], masks[right[0], f]) > AGREE:
            out[f] = masks[near, f]
    # Outside the starts nobody can confirm the mask, so a jump to another place ends the track.
    for k, step in ((seeds[members[0]], -1), (seeds[members[-1]], 1)):
        last = out[k]
        for f in range(k + step, len(out) if step > 0 else -1, step):
            if out[f].any() and overlap(out[f], last) < JUMP:
                out[f::step] = 0
                break
            last = out[f] if out[f].any() else last
    return out, far


def extent(mask, crop):
    """Box of a mask in full-picture pixels, or None."""
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(np.unpackbits(np.bitwise_or.reduce(mask, 0)))
    if not len(rows):
        return None
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1]) + np.array(crop[:2] * 2)


def finish(spec, masks, boxes, colors, cams, court):
    """Join the pieces to players with the masks of SAM 2. Returns the players file and the masks."""
    first, crop = spec["first"], spec["crop"]
    seeds = [min(p["boxes"]) - first for p in spec["players"]]
    two = holds_two(masks)
    groups = [g for g in group(seeds, masks) if not two[g].all()]
    groups = [[k for k in g if not two[k]] for g in groups]
    joined = [combine(g, seeds, masks) for g in groups]
    # Behind another person, SAM 2 can jump to the wrong one. The player with the nearer start keeps the mask.
    for (a, far_a), (b, far_b) in combinations(joined, 2):
        for f in range(len(a)):
            if overlap(a[f], b[f]) > AGREE:
                (a if far_a[f] > far_b[f] else b)[f] = 0
    tracks = []
    for mask, _ in joined:
        track = {}
        for f, m in enumerate(mask, first):
            e = extent(m, crop)
            if e is None or not len(boxes[f]):
                continue
            cut = np.clip(boxes[f][:, :4], crop[:2] * 2, [crop[0] + crop[2], crop[1] + crop[3]] * 2)
            near = iou(e[None].astype(float), cut)[0]
            if near.max() > SURE:
                track[f] = int(near.argmax())
        tracks.append(track)
    players, others = choose(tracks, boxes, cams, court)
    if len(players) < 2:
        raise SystemExit("Found fewer than 2 players. Check the detections and the cameras.")
    raider, other, way = find_raider(players, boxes, colors, cams)
    for k in range(len(players)):
        print(f"player {k}: shirt difference {other[k]:.0f}, way {way[k]:.1f} m{', raider' * (k == raider)}")
    names = {raider: "raider"}
    for k in range(len(players)):
        names.setdefault(k, f"defender_{len(names)}")
    people = [(names[k], players[k]) for k in sorted(names, key=lambda k: k != raider)]
    people += [(f"bystander_{k + 1}", t) for k, t in enumerate(others)]
    out = {"first": first, "last": spec["last"], "crop": crop, "players": []}
    for name, t in people:
        k = next(i for i, other in enumerate(tracks) if other is t)
        starts = {}
        for i in groups[k]:
            starts |= spec["players"][i]["boxes"]
        out["players"].append(
            {"name": name, "first": min(t), "last": max(t), "boxes": dict(sorted(starts.items()))}
        )
    found = np.stack([joined[next(i for i, o in enumerate(tracks) if o is t)][0] for _, t in people])
    return out, keep_tracks(found, out["players"], first)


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
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["start", "finish"])
    a.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), help="the raid, for start")
    a.add_argument("--folder", type=Path, default=ROOT / "data")
    args = a.parse_args()
    if args.step == "start" and not args.frames:
        a.error("start needs --frames FIRST LAST")
    pieces_file = args.folder / "pieces.json"
    spec = read_players(pieces_file) if args.step == "finish" else None
    first, last = args.frames if args.step == "start" else (spec["first"], spec["last"])
    want = range(first, last + 1)
    d = np.load(args.folder / "detections.npz")
    rows = np.c_[d["box"], d["score"]]
    court, cams = load_cameras(args.folder / "cameras.json")
    cams = {f: cams[f] for f in want}
    frames = read_frames(CLIP, keep=set(want))
    boxes, colors = read(frames, {f: rows[d["frame"] == f] for f in want}, cams, court)
    if args.step == "start":
        spec = start(boxes, colors, cams, court)
        pieces_file.write_text(json.dumps(spec, indent=1))
        print(f"{len(spec['players'])} pieces in {pieces_file}")
        return
    names, _, crop, masks = load_packed(args.folder / "pieces.npz")
    if names != [p["name"] for p in spec["players"]] or list(crop) != spec["crop"]:
        raise SystemExit("pieces.npz does not fit pieces.json. Run raid3d.masks again.")
    out, masks = finish(spec, masks, boxes, colors, cams, court)
    (args.folder / "players.json").write_text(json.dumps(out, indent=1))
    save(args.folder / "masks.npz", [p["name"] for p in out["players"]], first, crop, masks)
    cv2.imwrite(str(args.folder / "players.jpg"), draw(frames, out))
    print(f"{len(out['players'])} people. Look at {args.folder / 'players.jpg'} before you go on.")


if __name__ == "__main__":
    main()
