"""Write the small scene that the Python and the TypeScript reader are both tested with.

Run it after a change of the file format: uv run python tests/make_golden.py
"""

import base64
import json
import tempfile
from pathlib import Path

import numpy as np

from raid3d.scene import read_scene, write_scene

GOLDEN = Path(__file__).resolve().parents[1] / "web/src/scene/golden.json"


def small_scene():
    rng = np.random.default_rng(7)
    start = rng.uniform(-3, 12, (2, 1, 6, 3))
    positions = start + np.cumsum(rng.normal(0, 0.05, (2, 4, 6, 3)), axis=1)
    positions[1, 2:] = 0  # a player who leaves
    positions[0, 1, 2] = [-20, 30, 0]  # a step that wraps in 16 bits
    faces = [4, 1, 0, 1, 4, 5, 2, 5, 1]  # vertex 3 has no face
    return {"players": [{}, {}], "frames": 4, "vertices": 6, "faces": faces}, positions


def main():
    meta, positions = small_scene()
    seen = np.arange(48, dtype=np.uint8).reshape(2, 4, 6)
    with tempfile.TemporaryDirectory() as folder:
        write_scene(f"{folder}/s", meta, positions, seen)
        data = Path(f"{folder}/s").read_bytes()
        meta, positions, seen = read_scene(f"{folder}/s")
    golden = {
        "file": base64.b64encode(data).decode(),
        "faces": meta["faces"],
        "positions": positions.round(3).ravel().tolist(),
        "seen": seen.ravel().tolist(),
    }
    GOLDEN.write_text(json.dumps(golden) + "\n")


if __name__ == "__main__":
    main()
