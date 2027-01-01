# raid3d

Turns one kabaddi video into a 3D replay of the raid that you can turn in the browser.

**[Open the demo](https://kunj157.github.io/raid3d/)**

[![The raid in 3D: the raider in yellow, the defenders in red](docs/preview.webp)](https://kunj157.github.io/raid3d/)

## How it works

1. **Court:** the program finds the painted lines. They give the position and focal length of the camera in each frame.
2. **Players:** a person detector finds all people, and the court lines remove everybody who is not on the court. SAM 2 connects the short, sure parts of each track, also when players hide each other. The shirts and the way that each player walks tell who is the raider.
3. **Masks:** SAM 2 gives the outline of each player through the tackle.
4. **Bodies:** SAM 3D Body makes a 3D body for each player and frame.
5. **Scene:** all bodies go onto the court in metres, and the motion becomes smooth.
6. **Analysis:** the 3D positions give the raid report.
7. **Viewer:** a web page shows the raid and the report.

## Try it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv run python scripts/get_clip.py            # download the demo clip
uv run python -m raid3d.calibrate_clip       # write data/cameras.json, about 1 minute
```

The players and the 3D bodies need a GPU. [notebooks/players.ipynb](notebooks/players.ipynb) finds the court lines, the players and their masks on a free Colab GPU. You check two pictures, and you can correct the result in a small text file.

[notebooks/bodies.ipynb](notebooks/bodies.ipynb) makes the 3D bodies on a free Colab GPU. You need access to the [SAM 3D Body weights](https://huggingface.co/facebook/sam-3d-body-dinov3). It uses the checked masks and cameras in [demo](demo), or the files from your own run.

The viewer needs [Node.js](https://nodejs.org) 22. The demo scene is in `web/public`. To show your own run, replace `raid.scene` and `clip.webp` there with the files from the notebook:

```bash
cd web
npm ci
npm run dev
```

## Results on the demo clip

- The court of 13 x 10 m fits the painted lines with a median error of 0.7 pixels in 330 frames.
- The scene has 5 players in 85 frames (2.8 seconds). The first contact is after 2.4 seconds.
- In the video picture, the finished 3D bodies cover 78 to 87 % of the player masks (median for each player).
- The feet of the 3D bodies are 10 to 14 cm away from the feet in the masks (median for each player, only frames with a clear view). In 1 of 10 frames the difference is more than 30 to 90 cm.

`uv run python -m raid3d.check_scene web/public/raid.scene` prints the last two results. They show the agreement with the video, not the error in 3D.

The demo scene uses player masks that started from hand-drawn boxes. The automatic way was compared with them in a run on Colab:

- It finds all 5 players, the raider and the official in front of the camera, with one track for each person.
- The masks overlap with the hand-started masks by 89 to 94 % (median IoU for each player).
- The court lines found by the program and the lines marked by hand give floor positions that differ by 3 cm or less during the raid.
- The step that joins the tracks was repeated 20 times with person boxes that were changed a little. It found the same 5 players each time.

## The raid report

`uv run python -m raid3d.analysis web/public/raid.scene` finds these things in the 3D scene:

| Result | How it is found |
| --- | --- |
| Moments | Defenders who hold each other, the turn of the raider, the closed way home, the contact |
| Lines | The deepest foot of the raider on the floor, compared with the baulk line and the bonus line |
| Speed | The movement in 1/3 second, only when the video shows the player clearly |
| Way home | The part of the mid line that the raider reaches first, if everybody keeps their speed for 0.3 seconds and then runs equally fast. A speed that is not sure does not count. A hidden defender does not count |
| Hold | The places where the body of the catcher touches the raider |

## Limits

- One camera cannot see hidden arms and legs. The 3D bodies are estimates, and their error is not measured.
- A man in front of the camera hides three defenders. They leave the replay after frames 157, 161 and 191 of the clip.
- The distance and the way home count only the defenders in the replay at that moment.
- The demo uses one clip from one gym. The settings that find the court and the players were chosen and checked on this clip only, so look at the two pictures in the notebook.
- The 3D bodies of the demo come from the hand-started masks. The automatic masks did not go through the body model yet.
- The camera can turn, but it must not zoom or move to another place.

## Plan until version 1.0.0

| Version | Goal |
| --- | --- |
| 0.3 (done) | Less work by hand: the program finds the players and the court lines |
| 0.4 | A second raid from another video, and a list of raids in the viewer |
| 0.5 | Compare raids: how they end, where raiders go and where defenders hold them |
| 1.0.0 | The full way from a club video to the report, with a measured 3D error and a file format that stays |

Versions 0.4 and 0.5 need videos from clubs. Do you have some? [Open an issue](https://github.com/Kunj157/raid3d/issues).

## Licences

- The code has the MIT licence.
- The demo clip is ["Kabaddi-japan-2015-10-4.webm"](https://commons.wikimedia.org/wiki/File:Kabaddi-japan-2015-10-4.webm) by Nesnad, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Pictures and videos made from it have the same licence.
- The notebook for the players downloads the person detector YOLO26 from [Ultralytics](https://github.com/ultralytics/ultralytics), which has the AGPL-3.0 licence. It is not a part of raid3d.
- The model weights are not in this repository. SAM 3D Body has the [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE).
