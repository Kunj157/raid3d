# Checked data of the demo clip

- `cameras.json`: the camera in each of the 330 frames, from `raid3d.calibrate_clip`.
- `masks.npz`: the player masks in frames 120 to 204, from `raid3d.masks` with SAM 2.1 small.

`raid3d.check_masks` finds no two players that share a mask. With these files, you do not need SAM 2.

Both files come from "Kabaddi-japan-2015-10-4.webm" by Nesnad and have the same licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
