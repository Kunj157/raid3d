# raid3d

Turns one kabaddi video into a 3D replay of the raid that you can turn in the browser.

**Status:** in development. The camera, the player masks and the web viewer work. The 3D bodies need one run on a Colab GPU.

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

The 3D bodies need a GPU. [notebooks/bodies.ipynb](notebooks/bodies.ipynb) makes them on a free Colab GPU. You need access to the [SAM 3D Body weights](https://huggingface.co/facebook/sam-3d-body-dinov3). The checked masks and cameras are in [demo](demo).

The viewer needs [Node.js](https://nodejs.org) 22 and the two files from the notebook in `web/public`:

```bash
cd web
npm ci
npm run dev
```

On the demo clip, the court of 13 x 10 m fits the painted lines with a median error of 0.7 pixels in 330 frames.

## Limits

- One camera cannot see hidden arms and legs. The 3D bodies are estimates, and their error is not measured.
- A man in front of the camera hides three defenders. They leave the replay after frames 157, 161 and 191 of the clip.
- The free space counts only the defenders in the replay at that moment.
- The demo uses one clip from one gym.

## Licences

- The code has the MIT licence.
- The demo clip is ["Kabaddi-japan-2015-10-4.webm"](https://commons.wikimedia.org/wiki/File:Kabaddi-japan-2015-10-4.webm) by Nesnad, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Pictures and videos made from it have the same licence.
- The model weights are not in this repository. SAM 3D Body has the [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE).
