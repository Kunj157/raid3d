"""Find out what happened in the raid: moments, lines, speeds, the hold, and who reaches which place first.

Everything comes from the scene file, so it needs no GPU and no video. The result goes into the
header of the scene file as "analysis". A value that the video does not support is None.
"""

import argparse
from itertools import combinations, pairwise

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

WINDOW = 11  # frames for a speed, about 1/3 second
CLEAR = 0.4  # part of the body that the video must show in the whole window
LEAD = 0.3  # seconds that a player keeps the present speed before they can turn
FLOOR = 0.03  # a foot lower than this is on the floor
TOUCH, LET_GO = 0.03, 0.06  # metres between two bodies
CHAIN = 0.1  # metres between two defenders who hold each other


def label(name):
    """defender_7: Defender 7, defender_left: Left defender, defender_catcher: Catcher."""
    role, _, rest = name.partition("_")
    if not rest or rest.isdigit():
        return name.replace("_", " ").capitalize()
    return rest.capitalize() if rest == "catcher" else f"{rest.capitalize()} {role}"


def runs(mask):
    """(first, last) of each run of True."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist(), strict=True))


def bridge(mask, gap):
    """Close the holes of up to `gap` frames between two runs."""
    out = np.array(mask, bool)
    for (_, a), (b, _) in pairwise(runs(mask)):
        if b - a - 1 <= gap:
            out[a:b] = True
    return out


def window(frame, present):
    """First and last frame of the speed window. It does not go over a time where the player is away."""
    a, b = next(r for r in runs(present) if r[0] <= frame <= r[1])
    return max(frame - WINDOW // 2, a), min(frame + WINDOW // 2, b)


def distance(ground, present):
    """Length of the smooth path in metres, without the times where the player is away."""
    total = 0.0
    for a, b in runs(present):
        n = b - a + 1
        if n >= 5:
            path = savgol_filter(ground[a : b + 1], min(WINDOW, n - 1 + n % 2), 2, axis=0)
            total += np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    return float(total)


def velocity(ground, present, fps):
    """Movement over the window in m/s: [frames, 2]. Zero when the player is not there."""
    out = np.zeros_like(ground)
    for f in np.flatnonzero(present):
        a, b = window(f, present)
        if b > a:
            out[f] = (ground[b] - ground[a]) * fps / (b - a)
    return out


def sure(visible, present):
    """Frames where the video shows the player in the whole, complete speed window."""
    out = np.zeros(len(present), bool)
    for f in np.flatnonzero(present):
        a, b = window(f, present)
        out[f] = b - a == WINDOW - 1 and min(visible[a : b + 1]) >= CLEAR
    return out


def gaps(a, b, both):
    """Smallest distance between two bodies in each frame, NaN when one is not there."""
    out = np.full(len(both), np.nan)
    for f in np.flatnonzero(both):
        out[f] = cKDTree(a[f]).query(b[f])[0].min()
    return out


def normals(verts, faces):
    n = np.zeros_like(verts)
    t = verts[faces]
    each = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for i in range(3):
        np.add.at(n, faces[:, i], each)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def depth(verts, other, faces):
    """Distance of each vertex to the surface of the other body. Negative inside of it."""
    near, j = cKDTree(other).query(verts)
    inside = ((verts - other[j]) * normals(other, faces)[j]).sum(1) < 0
    return np.where(inside & (near < 0.15), -near, near)


def hold(raider, catcher, faces, frames):
    """Vertices of the raider that the catcher touches, for each frame.

    A touch starts below TOUCH and ends above LET_GO, so that small errors do not make it flicker.
    """
    on, out = np.zeros(raider.shape[1], bool), []
    for f in frames:
        d = depth(raider[f], catcher[f], faces)
        on = (d < TOUCH) | (on & (d < LET_GO))
        out.append(np.flatnonzero(on).tolist())
    return out


def open_line(raider, others, court, step=0.05):
    """Metres of the mid line, without the lobbies, that the raider reaches before all others."""
    y = np.arange(court["y"][1] + step / 2, court["y"][2], step)
    line = np.stack([np.full_like(y, court["x"][3]), y], 1)
    own = np.linalg.norm(line - raider, axis=1)
    free = np.ones(len(y), bool)
    for p in others:
        free &= own < np.linalg.norm(line - p, axis=1)
    return float(free.sum() * step)


def turn(ground, clear, fps, until):
    """The frame where the raider stops and goes back, or None."""
    half = WINDOW
    best = None
    for f in range(half, until - half):
        if not clear[f - half : f + half + 1].all():
            continue
        before, after = ground[f] - ground[f - half], ground[f + half] - ground[f]
        size = np.linalg.norm(before) * np.linalg.norm(after)
        if min(np.linalg.norm(before), np.linalg.norm(after)) < 0.25 or before @ after > -0.3 * size:
            continue
        slow = np.linalg.norm(ground[f + 2] - ground[f - 2]) * fps / 4
        if best is None or slow < best[0]:
            best = (slow, f)
    return best and best[1]


def analyse(meta, positions):
    court, fps, n = meta["court"], meta["fps"], meta["frames"]
    faces = np.reshape(meta["faces"], (-1, 3))
    people = meta["players"]
    present = np.array([p["present"] for p in people], bool)
    visible = np.array([p["visible"] for p in people], float)
    raider = next(k for k, p in enumerate(people) if p["role"] == "raider")
    others = [k for k in range(len(people)) if k != raider]
    ground = positions.mean(2)[..., :2]
    speed_xy = np.stack([velocity(g, p, fps) for g, p in zip(ground, present, strict=True)])
    speed = np.linalg.norm(speed_xy, axis=2)
    clear = np.stack([sure(v, p) for v, p in zip(visible, present, strict=True)])
    # A speed that is not sure does not count. The change is soft, so that the floor does not jump.
    trust = uniform_filter1d(clear.astype(float), 7, axis=1, mode="nearest") * present
    ahead = ground + speed_xy * LEAD * trust[..., None]

    way_home = [
        round(open_line(ahead[raider, f], [ahead[k, f] for k in others if present[k, f]], court), 1)
        if present[raider, f]
        else None
        for f in range(n)
    ]

    table = []
    for k, p in enumerate(people):
        idx = np.flatnonzero(present[k])
        table.append(
            {
                "label": label(p["name"]),
                "distance": round(distance(ground[k], present[k]), 1),
                "topSpeed": round(float(speed[k, clear[k]].max()), 1) if clear[k].any() else None,
                "seen": round(float(visible[k, idx].mean()), 2),
            }
        )

    # How deep the raider was with a foot on the floor. Only frames where the video shows most of them.
    deepest = None
    for f in np.flatnonzero(present[raider] & (visible[raider] >= CLEAR)):
        v = positions[raider, f]
        x = float(v[v[:, 2] < FLOOR, 0].min(initial=np.inf))  # in a jump no foot is on the floor
        if np.isfinite(x) and (deepest is None or x < deepest[0]):
            deepest = (x, int(f))
    lines = deepest and {
        "frame": deepest[1],
        "pastBaulk": round(court["x"][2] - deepest[0], 2),
        "pastBonus": round(court["x"][1] - deepest[0], 2),
    }

    moments = []

    def add(frame, kind, text):
        moments.append({"frame": int(frame), "kind": kind, "text": text})

    for a, b in combinations(others, 2):
        near = np.nan_to_num(gaps(positions[a], positions[b], present[a] & present[b]), nan=9) < CHAIN
        for first, last in runs(bridge(near, 3)):
            if last - first + 1 >= fps / 2:
                who = f"{label(people[a]['name'])} and {label(people[b]['name']).lower()}"
                gone = last < n - 1 and not (present[a, last + 1] and present[b, last + 1])
                end = f"{', seen' if gone else ''} until {last / fps:.1f} s" if last < n - 1 else ""
                add(first, "chain", f"{who} hold each other{end}")

    touch = np.array([9 if g is None else g for g in meta["gap"]]) <= CHAIN
    grip = None
    last_run = runs(bridge(touch, 3))[-1:]
    if last_run and last_run[0][1] - last_run[0][0] + 1 >= 5:
        first, last = last_run[0]
        catcher = meta["gapPlayer"][first]
        frames = [f for f in range(first, last + 1) if present[catcher, f]]
        touched = hold(positions[raider], positions[catcher], faces, frames)
        heights = [
            float(positions[raider, f, t, 2].mean()) for f, t in zip(frames, touched, strict=True) if t
        ]
        grip = {
            "first": first,
            "player": catcher,
            "vertices": touched,
            "from": round(heights[0], 1),
            "to": round(heights[-1], 1),
        }
        both = present[raider] & present[catcher]
        apart = np.linalg.norm(ground[catcher] - ground[raider], axis=1)[:, None]
        closing = -velocity(apart, both, fps)[:, 0]
        ok = clear[raider] & clear[catcher]
        ok[first + 1 :] = False
        if ok.any():
            f = int(np.where(ok, closing, -9).argmax())
            grip["closing"] = round(float(closing[f]), 1)
            grip["raiderSpeed"], grip["catcherSpeed"] = (
                round(float(speed[k, f]), 1) for k in (raider, catcher)
            )
            add(f, "closing", f"The raider and the catcher come together at {closing[f]:.1f} m/s")
        name = label(people[catcher]["name"])
        add(
            first,
            "contact",
            f"{name if name[-1].isdigit() else 'The ' + name.lower()} gets hold of the raider",
        )

    back = turn(ground[raider], clear[raider], fps, grip["first"] if grip else n)
    if back is not None:
        add(back, "turn", "The raider stops and turns back")
    until = grip["first"] if grip else n
    way_home[until:] = [None] * (n - until)  # the raider is held
    closed = runs([w == 0 for w in way_home])
    if closed:
        add(closed[-1][0], "closed", "The way back to the mid line is closed")
    moments.sort(key=lambda m: m["frame"])

    return {
        "moments": moments,
        "lines": lines,
        "hold": grip,
        "players": table,
        "speed": [round(float(speed[raider, f]), 1) if clear[raider, f] else None for f in range(n)],
        "wayHome": way_home,
        "wayHomeOf": court["y"][2] - court["y"][1],
        "ahead": ahead.round(2).tolist(),
        "lead": LEAD,
    }


def main(path):
    from .scene import read_scene, write_scene

    meta, positions, seen = read_scene(path)
    meta["analysis"] = analyse(meta, positions)
    write_scene(path, meta, positions, seen)
    return meta["analysis"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("scene", help="the scene file, which also gets the result")
    result = main(a.parse_args().scene)
    for m in result["moments"]:
        print(m["frame"], m["text"])
    for p in result["players"]:
        print(p)
