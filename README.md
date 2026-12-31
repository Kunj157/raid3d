# raid3d

Turns one kabaddi video into a 3D replay of the raid that you can turn in the browser.

**Status:** in development. The court calibration works. The 3D bodies and the web viewer come next.

## How it works

1. **Court:** the painted lines give the position and focal length of the camera in each frame.
2. **Masks:** SAM 2 follows each player through the tackle.
3. **Bodies:** SAM 3D Body makes a 3D body for each player and frame.
4. **Scene:** all bodies go onto the court in metres, and the motion becomes smooth.
5. **Viewer:** a web page shows the raid in 3D.

## Try it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv run python scripts/get_clip.py            # download the demo clip
uv run python -m raid3d.calibrate_clip       # write data/cameras.json, about 1 minute
```

On the demo clip, the court of 13 x 10 m fits the painted lines with a median error of 0.7 pixels in 330 frames.

## Limits

- One camera cannot see hidden arms and legs. The 3D bodies are estimates, and their error is not measured.
- The demo uses one clip from one gym.

## Licences

- The code has the MIT licence.
- The demo clip is ["Kabaddi-japan-2015-10-4.webm"](https://commons.wikimedia.org/wiki/File:Kabaddi-japan-2015-10-4.webm) by Nesnad, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Pictures and videos made from it have the same licence.
- The model weights are not in this repository. SAM 3D Body has the [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE).
